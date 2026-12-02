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
