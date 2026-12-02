package llm

import "testing"

// TestRequiredImageOffloadMatchesDSH pins the rule: excesses are rounded up to their
// quantum, then the oldest images are taken until both targets are met.
func TestRequiredImageOffloadMatchesDSH(t *testing.T) {
	budget := ImageBudget{MaxImages: 10, MaxBytes: 1000, CountQuantum: 5, ByteQuantum: 100}
	cases := []struct {
		name    string
		lengths []int64
		want    int
	}{
		{"empty", nil, 0},
		{"under", []int64{100, 100}, 0},
		{"count excess rounds up", make([]int64, 13), 5},
		{"count excess rounds up twice", make([]int64, 16), 10},
		{"byte excess", []int64{600, 600}, 1},
		{"both", []int64{600, 600, 600, 600, 600, 600, 600, 600, 600, 600, 600}, 10},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			lengths := tc.lengths
			if len(lengths) == 0 && tc.want == 5 {
				for i := range lengths {
					lengths[i] = 1
				}
			}
			// Zero-length fixtures stand for one byte; the budget is about counts here.
			for i := range lengths {
				if lengths[i] == 0 {
					lengths[i] = 1
				}
			}
			if got := RequiredImageOffload(lengths, budget); got != tc.want {
				t.Fatalf("RequiredImageOffload(%d images) = %d, want %d", len(lengths), got, tc.want)
			}
		})
	}
}

// TestRequiredImageOffloadDefaultsAreBounded: an undeclared budget is DSH's, not
// "unlimited" -- 700 images in one request is over the 600 default.
func TestRequiredImageOffloadDefaultsAreBounded(t *testing.T) {
	lengths := make([]int64, 700)
	for i := range lengths {
		lengths[i] = 1
	}
	got := RequiredImageOffload(lengths, ImageBudget{})
	if got == 0 {
		t.Fatal("an undeclared budget allowed an unlimited request")
	}
	if got%DefaultImageOffloadCountQuantum != 0 {
		t.Fatalf("offload count %d is not a multiple of the %d quantum", got, DefaultImageOffloadCountQuantum)
	}
}

func TestProjectOffloadedImages(t *testing.T) {
	messages := []Message{
		{Role: "user", Content: "look", Images: []Image{{Name: "a.png", Data: []byte("x")}, {Name: "b.png", Data: []byte("y")}}},
	}
	out := ProjectOffloadedImages(messages, map[int]map[int]bool{0: {0: true}})
	if len(out[0].Images) != 1 || out[0].Images[0].Name != "b.png" {
		t.Fatalf("images = %+v", out[0].Images)
	}
	if want := "image omitted to fit request image limits"; !contains(out[0].Content, want) {
		t.Fatalf("placeholder missing from %q", out[0].Content)
	}
	// The input is not mutated: the decision lives in the log, not in a shared slice.
	if len(messages[0].Images) != 2 {
		t.Fatal("the caller's message was mutated")
	}
}

func contains(text, part string) bool {
	return len(part) == 0 || (len(text) >= len(part) && (func() bool {
		for i := 0; i+len(part) <= len(text); i++ {
			if text[i:i+len(part)] == part {
				return true
			}
		}
		return false
	})())
}

// TestDefaultImageBudgetUsesTheInlineQuantum: this backend sends images inline
// (base64), so the default budget must round with the inline quantum. The raw 64 MiB
// quantum against a 20 MiB inline ceiling would round a small overflow past the
// ceiling and offload every image.
func TestDefaultImageBudgetUsesTheInlineQuantum(t *testing.T) {
	budget := DefaultImageBudget()
	if budget.ByteQuantum != DefaultInlineImageOffloadByteQuantum {
		t.Fatalf("byteQuantum = %d, want the inline quantum %d", budget.ByteQuantum, DefaultInlineImageOffloadByteQuantum)
	}
	if budget.ByteQuantum > budget.MaxBytes {
		t.Fatalf("byteQuantum %d exceeds maxBytes %d", budget.ByteQuantum, budget.MaxBytes)
	}
}

// TestInlineOverflowOffloadsOnlyTheOldest is the case the wrong quantum broke: two
// 12 MiB inline images against a 20 MiB ceiling overflow by 4 MiB, which rounds to one
// 10 MiB quantum -- one image, not both.
func TestInlineOverflowOffloadsOnlyTheOldest(t *testing.T) {
	budget := DefaultImageBudget()
	lengths := []int64{12 << 20, 12 << 20}
	if got := RequiredImageOffload(lengths, budget); got != 1 {
		t.Fatalf("offloaded %d of 2 images, want 1", got)
	}
	// The failure mode, stated as a test: the raw quantum would take both.
	if got := RequiredImageOffload(lengths, ImageBudget{MaxImages: 600, MaxBytes: 20 << 20, CountQuantum: 20, ByteQuantum: 64 << 20}); got != 2 {
		t.Fatalf("the raw quantum offloaded %d images, expected the two-image failure this pins", got)
	}
}

// TestImageBudgetRejectsAQuantumAboveItsCeiling keeps DSH's load-time invariant.
func TestImageBudgetRejectsAQuantumAboveItsCeiling(t *testing.T) {
	bad := ImageBudget{MaxImages: 600, MaxBytes: 20 << 20, CountQuantum: 20, ByteQuantum: 64 << 20}
	if err := bad.Validate(); err == nil {
		t.Fatal("a quantum above the ceiling was accepted")
	}
	if err := DefaultImageBudget().Validate(); err != nil {
		t.Fatalf("the default budget is invalid: %v", err)
	}
	// WithDefaults clamps what a caller hands over, so the arithmetic cannot use the
	// oversized quantum even when the caller never validates.
	if got := bad.WithDefaults(); got.ByteQuantum > got.MaxBytes {
		t.Fatalf("clamped budget still has quantum %d > max %d", got.ByteQuantum, got.MaxBytes)
	}
}
