package agent

import (
	"context"
	"strings"
	"testing"
	"time"

	"github.com/xhd2015/deepseek-harness-go/session"
)

// TestTimeContextFirstReadingMatchesDSH pins the shape of the first reading.
//
// The elapsed line is "unavailable" on the first step of a session: DSH measures
// from the message the model saw before this step's input, and there is none.
func TestTimeContextFirstReadingMatchesDSH(t *testing.T) {
	runner, opened, _ := newTitleFixture(t, "Name")
	message, ok, err := produceOnly(t, timeContextInjector{runner: runner}, injectInput{sess: opened, turn: 1, step: 1})
	if err != nil || !ok {
		t.Fatalf("first reading: ok=%v err=%v", ok, err)
	}
	if !strings.HasPrefix(message.text, "<system-reminder>\nTime sampled while preparing turn 1, step 1: ") {
		t.Fatalf("text = %q", message.text)
	}
	if !strings.Contains(message.text, "\nBrowser time zone for this request: ") {
		t.Fatalf("text = %q", message.text)
	}
	if !strings.HasSuffix(message.text, "\nElapsed since the preceding model-visible message: unavailable.\n</system-reminder>") {
		t.Fatalf("text = %q", message.text)
	}
	sections, _ := message.source["sections"].([]runtimeSection)
	if len(sections) != 1 || sections[0].Name != timeContextKind {
		t.Fatalf("sections = %+v", message.source["sections"])
	}
	if strings.Contains(sections[0].Text, "<system-reminder>") {
		t.Fatalf("the section carries the frame it must not: %q", sections[0].Text)
	}
	if message.source["kind"] != timeContextKind || message.source["form"] != timeContextForm {
		t.Fatalf("source = %+v", message.source)
	}
}

// TestTimeContextLaterStepMeasuresFromThePreviousReading: inside one turn the
// baseline is the last reading, not the last message.
func TestTimeContextLaterStepMeasuresFromThePreviousReading(t *testing.T) {
	runner, opened, _ := newTitleFixture(t, "Name")
	if _, err := opened.Append(session.EventTurnStart, map[string]any{"turn": 1}); err != nil {
		t.Fatalf("turn start: %v", err)
	}
	producer := timeContextInjector{runner: runner}
	first, ok, _ := produceOnly(t, producer, injectInput{sess: opened, turn: 1, step: 1})
	if !ok {
		t.Fatal("no first reading")
	}
	appendInjectedOrFail(t, opened, first)
	runner.cfg.TimeContext.RefreshInterval = durationPointer(0)
	later, ok, _ := produceOnly(t, producer, injectInput{sess: opened, turn: 1, step: 2})
	if !ok {
		t.Fatal("a second step produced no reading")
	}
	if !strings.Contains(later.text, "Elapsed since the preceding step context: ") {
		t.Fatalf("later reading = %q", later.text)
	}
	if strings.Contains(later.text, "step context: unavailable") {
		t.Fatalf("later reading has no baseline: %q", later.text)
	}
}

// TestTimeContextThrottle: the default interval suppresses a second reading; an
// interval of zero reads the clock at every step.
func TestTimeContextThrottle(t *testing.T) {
	runner, opened, _ := newTitleFixture(t, "Name")
	producer := timeContextInjector{runner: runner}
	first, ok, _ := produceOnly(t, producer, injectInput{sess: opened, turn: 1, step: 1})
	if !ok {
		t.Fatal("no first reading")
	}
	appendInjectedOrFail(t, opened, first)
	if _, ok, _ := produceOnly(t, producer, injectInput{sess: opened, turn: 1, step: 2}); ok {
		t.Fatal("a reading inside the refresh interval was published")
	}
	runner.cfg.TimeContext.RefreshInterval = durationPointer(0)
	if _, ok, _ := produceOnly(t, producer, injectInput{sess: opened, turn: 1, step: 2}); !ok {
		t.Fatal("an interval of zero did not read the clock")
	}
}

// TestTimeContextZoneSentences covers the three policies a request can have.
func TestTimeContextZoneSentences(t *testing.T) {
	runner, opened, _ := newTitleFixture(t, "Name")
	runner.cfg.TimeContext.TimeZone = "Asia/Shanghai"
	// No reported zone: the fallback formats the clock and the model is told to ask.
	_, sentence := runner.browserZone(timeContextState{})
	if sentence != "Browser time zone for this request: unavailable. Ask the user to clarify otherwise-unqualified dates and times." {
		t.Fatalf("missing sentence = %q", sentence)
	}
	location, sentence := runner.browserZone(timeContextState{zones: []string{"Europe/Berlin"}})
	if sentence != "Browser time zone for this request: Europe/Berlin. Interpret otherwise-unqualified dates and times in this zone." {
		t.Fatalf("resolved sentence = %q", sentence)
	}
	if location.String() != "Europe/Berlin" {
		t.Fatalf("resolved zone = %q", location)
	}
	_, sentence = runner.browserZone(timeContextState{zones: []string{"Asia/Shanghai", "Europe/Berlin"}})
	if sentence != `Browser time zone for this request: mixed ["Asia/Shanghai","Europe/Berlin"]. Ask the user to clarify otherwise-unqualified dates and times.` {
		t.Fatalf("mixed sentence = %q", sentence)
	}
	_ = opened
}

// TestTimeContextStateExcludesThisStepsInput: the messages this step sends are
// already committed, and the baseline must stop before them.
func TestTimeContextStateExcludesThisStepsInput(t *testing.T) {
	_, opened, _ := newTitleFixture(t, "Name")
	if _, err := opened.Append(session.EventTurnStart, map[string]any{"turn": 1}); err != nil {
		t.Fatalf("turn start: %v", err)
	}
	stepStart, err := opened.Append(session.EventStepStart, map[string]any{"turn": 1, "step": 1})
	if err != nil {
		t.Fatalf("step start: %v", err)
	}
	// The claimed input is committed after step/start, the way the driver does it.
	if _, err := opened.AppendSurface(session.EventUserMessage, map[string]any{
		"role": "user", "id": session.NewID(),
		"content": []any{map[string]any{"type": "text", "text": "hi"}},
		"source":  map[string]any{"kind": "user", "clientTimeZone": "Asia/Shanghai"},
	}); err != nil {
		t.Fatalf("append: %v", err)
	}
	state, err := timeContextStateOf(context.Background(), opened, stepStart.Seq, -1, 0)
	if err != nil {
		t.Fatal(err)
	}
	if !state.lastMessageTime.IsZero() {
		t.Fatalf("the baseline included this step's own input: %v", state.lastMessageTime)
	}
	// The zone does count: DSH derives it from the batch being prepared.
	if len(state.zones) != 1 || state.zones[0] != "Asia/Shanghai" {
		t.Fatalf("zones = %v", state.zones)
	}
}

// TestFormatElapsed pins the compact whole-second units.
func TestFormatElapsed(t *testing.T) {
	cases := map[time.Duration]string{
		0:                              "0s",
		45 * time.Second:               "45s",
		10*time.Minute + 5*time.Second: "10m 5s",
		2*time.Hour + 3*time.Minute + 4*time.Second: "2h 3m 4s",
		26 * time.Hour:   "1d 2h 0s",
		-5 * time.Second: "0s",
	}
	for input, want := range cases {
		if got := formatElapsed(input); got != want {
			t.Fatalf("formatElapsed(%v) = %q, want %q", input, got, want)
		}
	}
}

func durationPointer(value time.Duration) *time.Duration { return &value }
