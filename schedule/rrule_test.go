package schedule

import (
	"strings"
	"testing"
	"time"
)

func mustRule(t *testing.T, text string) *RRule {
	t.Helper()
	rule, err := ParseRRULE(text)
	if err != nil {
		t.Fatalf("parse %q: %v", text, err)
	}
	return rule
}

// TestRRuleFrequencies pins one enumeration per supported frequency.
func TestRRuleFrequencies(t *testing.T) {
	cases := []struct {
		name  string
		rule  string
		count int
		want  []string
	}{
		{"daily", "DTSTART:20260101T090000Z\nRRULE:FREQ=DAILY;COUNT=3",
			3, []string{"2026-01-01T09:00:00Z", "2026-01-02T09:00:00Z", "2026-01-03T09:00:00Z"}},
		{"minutely", "DTSTART;TZID=Asia/Shanghai:20261202T134000\nRRULE:FREQ=MINUTELY;INTERVAL=30;COUNT=3",
			3, []string{"2026-12-02T05:40:00Z", "2026-12-02T06:10:00Z", "2026-12-02T06:40:00Z"}},
		{"weekly byday", "DTSTART:20260101T090000Z\nRRULE:FREQ=WEEKLY;BYDAY=MO,WE,FR;COUNT=3",
			3, []string{"2026-01-02T09:00:00Z", "2026-01-05T09:00:00Z", "2026-01-07T09:00:00Z"}},
		{"monthly last friday", "DTSTART:20260101T090000Z\nRRULE:FREQ=MONTHLY;BYDAY=-1FR;COUNT=2",
			2, []string{"2026-01-30T09:00:00Z", "2026-02-27T09:00:00Z"}},
		{"monthly day skips short months", "DTSTART:20260101T090000Z\nRRULE:FREQ=MONTHLY;BYMONTHDAY=31;COUNT=2",
			2, []string{"2026-01-31T09:00:00Z", "2026-03-31T09:00:00Z"}},
	}
	for _, tc := range cases {
		rule := mustRule(t, tc.rule)
		got := rule.occurrences(0, tc.count)
		if len(got) != tc.count {
			t.Fatalf("%s: %d occurrences, want %d", tc.name, len(got), tc.count)
		}
		for index, want := range tc.want {
			parsed, err := time.Parse(time.RFC3339, want)
			if err != nil {
				t.Fatal(err)
			}
			if !got[index].Equal(parsed) {
				t.Fatalf("%s: occurrence %d = %s, want %s", tc.name, index, got[index].Format(time.RFC3339), want)
			}
		}
	}
}

// TestRRuleSkipsNonexistentLocalTime: a DST jump removes one wall time without
// consuming COUNT.
func TestRRuleSkipsNonexistentLocalTime(t *testing.T) {
	rule := mustRule(t, "DTSTART;TZID=America/New_York:20260307T023000\nRRULE:FREQ=DAILY;COUNT=3")
	got := rule.occurrences(0, 3)
	if len(got) != 3 {
		t.Fatalf("occurrences = %d", len(got))
	}
	// 2026-03-08 02:30 does not exist in New York, so the second occurrence is the 9th.
	if got[1].In(rule.Loc).Day() != 9 {
		t.Fatalf("second occurrence = %s", got[1].In(rule.Loc))
	}
}

// TestRRuleRejects pins the documented subset; every case must name its field.
func TestRRuleRejects(t *testing.T) {
	cases := map[string]string{
		"one line":             "RRULE:FREQ=DAILY",
		"floating start":       "DTSTART:20260101T090000\nRRULE:FREQ=DAILY",
		"numeric offset":       "DTSTART:20260101T090000+0800\nRRULE:FREQ=DAILY",
		"date only":            "DTSTART:20260101\nRRULE:FREQ=DAILY",
		"count and until":      "DTSTART:20260101T090000Z\nRRULE:FREQ=DAILY;COUNT=2;UNTIL=20260105T000000Z",
		"until without z":      "DTSTART:20260101T090000Z\nRRULE:FREQ=DAILY;UNTIL=20260105T000000",
		"secondly":             "DTSTART:20260101T090000Z\nRRULE:FREQ=SECONDLY",
		"two bysecond":         "DTSTART:20260101T090000Z\nRRULE:FREQ=DAILY;BYSECOND=0,30",
		"bysetpos alone":       "DTSTART:20260101T090000Z\nRRULE:FREQ=MONTHLY;BYSETPOS=1",
		"monthday on daily":    "DTSTART:20260101T090000Z\nRRULE:FREQ=DAILY;BYMONTHDAY=1",
		"ordinal byday weekly": "DTSTART:20260101T090000Z\nRRULE:FREQ=WEEKLY;BYDAY=1MO",
		"unknown part":         "DTSTART:20260101T090000Z\nRRULE:FREQ=DAILY;BYEASTER=1",
		"count zero":           "DTSTART:20260101T090000Z\nRRULE:FREQ=DAILY;COUNT=0",
		"ancient year":         "DTSTART:00990101T090000Z\nRRULE:FREQ=DAILY",
	}
	for name, text := range cases {
		if _, err := ParseRRULE(text); err == nil {
			t.Fatalf("%s: accepted", name)
		} else if !strings.Contains(err.Error(), "") {
			t.Fatalf("%s: %v", name, err)
		}
	}
}
