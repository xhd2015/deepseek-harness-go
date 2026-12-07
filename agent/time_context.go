package agent

// The per-step clock reading.
//
// DSH appends one durable reading per eligible step
// (packages/context/time-context): the instant it prepared the request, the
// browser zone the open turn reported, and how long it has been since the last
// model-visible message. Without it the model cannot resolve "yesterday" or
// "just now" in anything a person says, and cannot tell that a gap of an hour
// passed between two prompts.
//
// Readings are throttled: one every ten minutes by default, because a reading per
// step would grow history with facts that rarely change. `refreshIntervalMs: 0`
// in a DSH profile means every step, and this backend reads the same value from
// the same place.

import (
	"fmt"
	"path/filepath"
	"strings"
	"time"

	"github.com/xhd2015/deepseek-harness-go/session"
)

const (
	timeContextKind = "time-context"
	timeContextForm = "snapshot"
	// defaultTimeContextRefresh is DSH's 600000 ms default.
	defaultTimeContextRefresh = 10 * time.Minute
)

// TimeContextConfig is the clock's configuration, read from the same profile
// values DSH's row accepts.
type TimeContextConfig struct {
	// RefreshInterval is the minimum gap between durable readings. Nil uses DSH's
	// ten minutes; a pointer to zero reads the clock at every step, which is what
	// `refreshIntervalMs: 0` selects in a DSH profile.
	RefreshInterval *time.Duration
	// TimeZone is the fallback display zone when the open turn reported no browser
	// zone, or more than one. Empty uses the process zone.
	TimeZone string
}

// refresh is the effective minimum gap between readings.
func (c TimeContextConfig) refresh() time.Duration {
	if c.RefreshInterval == nil {
		return defaultTimeContextRefresh
	}
	return *c.RefreshInterval
}

// timeContextInjector publishes the clock reading.
type timeContextInjector struct{ runner *Runner }

func (timeContextInjector) name() string { return timeContextKind }

func (i timeContextInjector) produce(in injectInput) (injected, bool, error) {
	now := time.Now()
	state := timeContextStateOf(in.sess, in.stepStartSeq)
	if refresh := i.runner.cfg.TimeContext.refresh(); refresh > 0 && !state.lastInjection.IsZero() {
		if now.Sub(state.lastInjection) < refresh {
			return injected{}, false, nil
		}
	}
	zone, browserLine := i.runner.browserZone(state)
	previous := state.lastMessageTime
	baseline := "model-visible message"
	if in.step > 1 {
		previous = state.lastTurnInjection
		baseline = "step context"
	}
	elapsed := "unavailable"
	if !previous.IsZero() {
		elapsed = formatElapsed(now.Sub(previous))
	}
	text := fmt.Sprintf("Time sampled while preparing turn %d, step %d: %s\n%s\nElapsed since the preceding %s: %s.",
		in.turn, in.step, formatClock(now, zone), browserLine, baseline, elapsed)
	return injected{
		text: "<system-reminder>\n" + text + "\n</system-reminder>",
		source: map[string]any{
			"kind":     timeContextKind,
			"form":     timeContextForm,
			"sections": []runtimeSection{{Name: timeContextKind, Text: text}},
		},
	}, true, nil
}

// browserZone resolves the display zone and the policy sentence for it.
//
// One reported zone is the answer. Several, or none, still need a zone to format
// the clock, so the configured fallback (or the process zone) formats it while the
// sentence tells the model to ask rather than guess.
func (r *Runner) browserZone(state timeContextState) (*time.Location, string) {
	if len(state.zones) == 1 {
		if location, err := time.LoadLocation(state.zones[0]); err == nil {
			return location, renderBrowserZoneResolved(state.zones[0])
		}
	}
	fallback := r.cfg.TimeContext.TimeZone
	if fallback == "" {
		fallback = processTimeZone()
	}
	location, err := time.LoadLocation(fallback)
	if err != nil {
		location = time.Local
	}
	if len(state.zones) > 1 {
		return location, renderBrowserZoneMixed(state.zones)
	}
	return location, renderBrowserZoneMissing()
}

// timeContextState is what the log says about time and zones.
type timeContextState struct {
	// lastMessageTime is the newest model-visible event before this step's input.
	lastMessageTime time.Time
	// lastInjection is the newest reading in the whole session, for the throttle.
	lastInjection time.Time
	// lastTurnInjection is the newest reading in the open turn, for a later step's
	// baseline.
	lastTurnInjection time.Time
	// zones are the distinct browser zones the open turn reported, in encounter
	// order.
	zones []string
}

// timeContextStateOf rebuilds the state from the log.
//
// `stepStartSeq` bounds the model-visible baseline: the messages this step is
// about to send are already committed here, and DSH measures from what the model
// saw *before* them, so the first step of a session reports "unavailable" rather
// than "0s".
func timeContextStateOf(sess *session.Session, stepStartSeq int64) timeContextState {
	var state timeContextState
	if sess == nil {
		return state
	}
	events := sess.Events()
	turnStart := int64(-1)
	for index := len(events) - 1; index >= 0; index-- {
		if events[index].Type == session.EventTurnStart {
			turnStart = events[index].Seq
			break
		}
	}
	for _, event := range events {
		switch event.Type {
		case session.EventUserMessage, session.EventAssistantMessage, session.EventToolResult:
			if stepStartSeq > 0 && event.Seq >= stepStartSeq {
				continue
			}
			if event.Time > state.lastMessageTime.UnixMilli() {
				state.lastMessageTime = time.UnixMilli(event.Time)
			}
		}
	}
	for _, event := range events {
		if event.Type != session.EventUserMessage || sourceKindOf(event) != timeContextKind {
			continue
		}
		state.lastInjection = time.UnixMilli(event.Time)
		if turnStart >= 0 && event.Seq > turnStart {
			state.lastTurnInjection = time.UnixMilli(event.Time)
		}
	}
	for _, event := range events {
		if event.Type != session.EventUserMessage || turnStart < 0 || event.Seq <= turnStart {
			continue
		}
		zone := clientTimeZoneOf(event)
		if zone == "" {
			continue
		}
		seen := false
		for _, existing := range state.zones {
			if existing == zone {
				seen = true
				break
			}
		}
		if !seen {
			state.zones = append(state.zones, zone)
		}
	}
	return state
}

// clientTimeZoneOf reads the zone a user message reported.
func clientTimeZoneOf(event session.Event) string {
	source := storedSourceOf(event)
	if source == nil {
		return ""
	}
	if kind, _ := source["kind"].(string); kind != "user" {
		return ""
	}
	zone, _ := source["clientTimeZone"].(string)
	return zone
}

// renderBrowserZoneResolved states the zone the turn reported.
func renderBrowserZoneResolved(zone string) string {
	return "Browser time zone for this request: " + zone + ". " +
		"Interpret otherwise-unqualified dates and times in this zone."
}

// renderBrowserZoneMixed states that the turn reported more than one zone.
func renderBrowserZoneMixed(zones []string) string {
	quoted := make([]string, 0, len(zones))
	for _, zone := range zones {
		quoted = append(quoted, jsonText(zone))
	}
	return "Browser time zone for this request: mixed [" + strings.Join(quoted, ",") + "]. " +
		"Ask the user to clarify otherwise-unqualified dates and times."
}

// renderBrowserZoneMissing states that no zone is known for this request.
func renderBrowserZoneMissing() string {
	return "Browser time zone for this request: unavailable. " +
		"Ask the user to clarify otherwise-unqualified dates and times."
}

// formatClock renders the instant as an ISO-shaped timestamp with numeric offset
// and the IANA zone, which is what a reader needs to resolve it later.
func formatClock(now time.Time, zone *time.Location) string {
	if zone != nil {
		now = now.In(zone)
	}
	return now.Format("2006-01-02T15:04:05-07:00") + "[" + now.Location().String() + "]"
}

// formatElapsed renders a duration in compact whole-second units: days, hours and
// minutes only when non-zero, seconds always.
func formatElapsed(elapsed time.Duration) string {
	if elapsed < 0 {
		// A backward wall-clock reading is a property of the clock, not of the span.
		elapsed = 0
	}
	seconds := int64(elapsed / time.Second)
	days := seconds / 86400
	seconds -= days * 86400
	hours := seconds / 3600
	seconds -= hours * 3600
	minutes := seconds / 60
	seconds -= minutes * 60
	parts := make([]string, 0, 4)
	if days > 0 {
		parts = append(parts, fmt.Sprintf("%dd", days))
	}
	if hours > 0 {
		parts = append(parts, fmt.Sprintf("%dh", hours))
	}
	if minutes > 0 {
		parts = append(parts, fmt.Sprintf("%dm", minutes))
	}
	parts = append(parts, fmt.Sprintf("%ds", seconds))
	return strings.Join(parts, " ")
}

// processTimeZone names the zone this process runs in, for a deployment that did
// not configure one.
//
// `time.Local.String()` answers "Local" unless TZ is set, which is not a name a
// reader can act on, so the platform's zoneinfo link is the second source.
func processTimeZone() string {
	if name := time.Local.String(); name != "" && name != "Local" {
		return name
	}
	if target, err := filepath.EvalSymlinks("/etc/localtime"); err == nil {
		const marker = "zoneinfo/"
		if index := strings.Index(target, marker); index >= 0 {
			return target[index+len(marker):]
		}
	}
	if name, offset := time.Now().Zone(); name != "" && offset != 0 {
		return name
	}
	return time.UTC.String()
}
