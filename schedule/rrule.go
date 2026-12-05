package schedule

import (
	"fmt"
	"sort"
	"strconv"
	"strings"
	"time"
)

// The bounded RFC 5545 subset DSH accepts (packages/util/time/src/rrule.ts).
//
// Input is exactly two content lines, DTSTART then RRULE. DTSTART is a real
// YYYYMMDDTHHMMSS wall time with either a UTC Z or an explicit IANA TZID;
// floating local times, numeric offsets, date-only values, and extra lines are
// rejected. Occurrences are enumerated in the start's zone: a nonexistent local
// time is skipped without consuming COUNT, and an ambiguous one takes the
// earlier instant.

// RRuleError is one rejected rule.
type RRuleError struct {
	Field   string
	Message string
}

func (e *RRuleError) Error() string { return e.Message }

func ruleError(field, message string, args ...any) error {
	return &RRuleError{Field: field, Message: fmt.Sprintf(message, args...)}
}

// RRule is one parsed recurrence.
type RRule struct {
	Freq       string
	Interval   int
	Count      int
	Until      *time.Time
	WKST       time.Weekday
	BySecond   []int
	ByMinute   []int
	ByHour     []int
	ByDay      []byDay
	ByMonth    []int
	ByMonthDay []int
	ByYearDay  []int
	ByWeekNo   []int
	BySetPos   []int
	Start      time.Time
	StartWall  time.Time
	Loc        *time.Location
	Line       string
}

// byDay is one BYDAY entry: an optional ordinal plus a weekday.
type byDay struct {
	Ordinal int
	Weekday time.Weekday
}

// RRuleFrequencies are the accepted FREQ values.
var RRuleFrequencies = map[string]bool{
	"MINUTELY": true, "HOURLY": true, "DAILY": true,
	"WEEKLY": true, "MONTHLY": true, "YEARLY": true,
}

// rruleWeekdays maps the two-letter weekday names.
var rruleWeekdays = map[string]time.Weekday{
	"MO": time.Monday, "TU": time.Tuesday, "WE": time.Wednesday, "TH": time.Thursday,
	"FR": time.Friday, "SA": time.Saturday, "SU": time.Sunday,
}

const (
	maxRRuleCount       = 1000
	maxPeriodCandidates = 10080
	maxSetPositions     = 31
	minRRuleYear        = 100
)

// ParseRRULE reads DSH's two-line RRULE input.
func ParseRRULE(text string) (*RRule, error) {
	lines := strings.Split(strings.TrimSpace(text), "\n")
	for index := range lines {
		lines[index] = strings.TrimSpace(lines[index])
	}
	content := make([]string, 0, 2)
	for _, line := range lines {
		if line != "" {
			content = append(content, line)
		}
	}
	if len(content) != 2 {
		return nil, ruleError("rrule", "rrule must contain exactly two nonempty lines: DTSTART and RRULE")
	}
	if !strings.HasPrefix(content[0], "DTSTART") {
		return nil, ruleError("dtstart", "the first line must be DTSTART")
	}
	if !strings.HasPrefix(content[1], "RRULE:") {
		return nil, ruleError("rrule", "the second line must be RRULE:")
	}
	start, loc, err := parseDTStart(content[0])
	if err != nil {
		return nil, err
	}
	local := start.In(loc)
	wall := time.Date(local.Year(), local.Month(), local.Day(), local.Hour(), local.Minute(), local.Second(), 0, time.UTC)
	rule := &RRule{Interval: 1, WKST: time.Monday, Start: start, StartWall: wall, Loc: loc, Line: text}
	if err := parseRRuleParts(rule, content[1][len("RRULE:"):]); err != nil {
		return nil, err
	}
	if err := validateRule(rule); err != nil {
		return nil, err
	}
	return rule, nil
}

func parseDTStart(line string) (time.Time, *time.Location, error) {
	body := strings.TrimPrefix(line, "DTSTART")
	var zone string
	if strings.HasPrefix(body, ";TZID=") {
		value := strings.TrimPrefix(body, ";TZID=")
		colon := strings.Index(value, ":")
		if colon < 0 {
			return time.Time{}, nil, ruleError("dtstart", "DTSTART TZID must be followed by a value")
		}
		zone = value[:colon]
		body = value[colon:]
	}
	if !strings.HasPrefix(body, ":") {
		return time.Time{}, nil, ruleError("dtstart", "DTSTART must be followed by a date-time")
	}
	value := strings.TrimPrefix(body, ":")
	utc := strings.HasSuffix(value, "Z")
	if utc {
		value = strings.TrimSuffix(value, "Z")
	}
	// DSH requires the full YYYYMMDDTHHMMSS form: a truncated HHMM is rejected.
	layout := "20060102T150405"
	if len(value) != len(layout) || !strings.Contains(value, "T") {
		return time.Time{}, nil, ruleError("dtstart", "DTSTART must be a real YYYYMMDDTHHMMSS date-time")
	}
	wall, err := time.ParseInLocation(layout, value, time.UTC)
	if err != nil {
		return time.Time{}, nil, ruleError("dtstart", "DTSTART is not a real date-time: %s", err)
	}
	if wall.Year() < minRRuleYear || wall.Year() > 9999 {
		return time.Time{}, nil, ruleError("dtstart", "DTSTART year must be between %d and 9999", minRRuleYear)
	}
	if utc {
		if zone != "" {
			return time.Time{}, nil, ruleError("dtstart", "DTSTART cannot carry both Z and TZID")
		}
		return wall.UTC(), time.UTC, nil
	}
	if zone == "" {
		return time.Time{}, nil, ruleError("dtstart", "DTSTART needs a UTC Z or an explicit TZID")
	}
	loc, err := time.LoadLocation(zone)
	if err != nil {
		return time.Time{}, nil, ruleError("dtstart", "DTSTART TZID %q is not an IANA zone", zone)
	}
	local := time.Date(wall.Year(), wall.Month(), wall.Day(), wall.Hour(), wall.Minute(), wall.Second(), 0, loc)
	if local.In(loc).Hour() != wall.Hour() || local.In(loc).Minute() != wall.Minute() {
		return time.Time{}, nil, ruleError("dtstart", "DTSTART names a local time that does not exist in %s", zone)
	}
	return local.UTC(), loc, nil
}

func parseRRuleParts(rule *RRule, body string) error {
	seen := map[string]bool{}
	for _, part := range strings.Split(body, ";") {
		if part == "" {
			continue
		}
		key, value, ok := strings.Cut(part, "=")
		if !ok || key == "" || value == "" {
			return ruleError("rrule", "RRULE part %q is malformed", part)
		}
		if seen[key] {
			return ruleError(strings.ToLower(key), "RRULE part %s appears twice", key)
		}
		seen[key] = true
		switch key {
		case "FREQ":
			rule.Freq = value
		case "INTERVAL":
			number, err := strconv.Atoi(value)
			if err != nil || number <= 0 {
				return ruleError("interval", "INTERVAL must be a positive integer")
			}
			rule.Interval = number
		case "COUNT":
			number, err := strconv.Atoi(value)
			if err != nil || number < 1 || number > maxRRuleCount {
				return ruleError("count", "COUNT must be between 1 and %d", maxRRuleCount)
			}
			rule.Count = number
		case "UNTIL":
			instant, err := time.Parse("20060102T150405Z", value)
			if err != nil {
				return ruleError("until", "UNTIL must be an absolute UTC date-time ending in Z")
			}
			utc := instant.UTC()
			rule.Until = &utc
		case "WKST":
			weekday, ok := rruleWeekdays[value]
			if !ok {
				return ruleError("wkst", "WKST must be a weekday from MO through SU")
			}
			rule.WKST = weekday
		case "BYSECOND", "BYMINUTE", "BYHOUR", "BYMONTHDAY", "BYYEARDAY", "BYWEEKNO", "BYMONTH", "BYSETPOS":
			values, err := parseIntList(value)
			if err != nil {
				return ruleError(strings.ToLower(key), "%s must be a list of integers", key)
			}
			switch key {
			case "BYSECOND":
				if len(values) != 1 {
					return ruleError("bysecond", "BYSECOND accepts exactly one value")
				}
				if values[0] < 0 || values[0] > 59 {
					return ruleError("bysecond", "BYSECOND must be 0 through 59")
				}
				rule.BySecond = values
			case "BYMINUTE":
				if err := rangeCheck(values, 0, 59, "BYMINUTE"); err != nil {
					return err
				}
				rule.ByMinute = values
			case "BYHOUR":
				if err := rangeCheck(values, 0, 23, "BYHOUR"); err != nil {
					return err
				}
				rule.ByHour = values
			case "BYMONTH":
				if err := rangeCheck(values, 1, 12, "BYMONTH"); err != nil {
					return err
				}
				rule.ByMonth = values
			case "BYMONTHDAY":
				for _, number := range values {
					if number == 0 || number < -31 || number > 31 {
						return ruleError("bymonthday", "BYMONTHDAY values must be -31 through -1 or 1 through 31")
					}
				}
				rule.ByMonthDay = values
			case "BYYEARDAY":
				for _, number := range values {
					if number == 0 || number < -366 || number > 366 {
						return ruleError("byyearday", "BYYEARDAY values must be -366 through -1 or 1 through 366")
					}
				}
				rule.ByYearDay = values
			case "BYWEEKNO":
				for _, number := range values {
					if number == 0 || number < -53 || number > 53 {
						return ruleError("byweekno", "BYWEEKNO values must be -53 through -1 or 1 through 53")
					}
				}
				rule.ByWeekNo = values
			case "BYSETPOS":
				if len(values) > maxSetPositions {
					return ruleError("bysetpos", "BYSETPOS accepts at most %d values", maxSetPositions)
				}
				for _, number := range values {
					if number == 0 || number < -366 || number > 366 {
						return ruleError("bysetpos", "BYSETPOS values must be -366 through -1 or 1 through 366")
					}
				}
				rule.BySetPos = values
			}
		case "BYDAY":
			days, err := parseByDay(value)
			if err != nil {
				return err
			}
			rule.ByDay = days
		default:
			return ruleError("rrule", "RRULE part %s is not supported", key)
		}
	}
	return nil
}

func parseIntList(value string) ([]int, error) {
	values := make([]int, 0)
	seen := map[int]bool{}
	for _, item := range strings.Split(value, ",") {
		number, err := strconv.Atoi(strings.TrimSpace(item))
		if err != nil {
			return nil, err
		}
		if seen[number] {
			return nil, fmt.Errorf("duplicate value %d", number)
		}
		seen[number] = true
		values = append(values, number)
	}
	if len(values) == 0 {
		return nil, fmt.Errorf("empty list")
	}
	sort.Ints(values)
	return values, nil
}

func rangeCheck(values []int, min, max int, name string) error {
	for _, number := range values {
		if number < min || number > max {
			return ruleError(strings.ToLower(name), "%s values must be %d through %d", name, min, max)
		}
	}
	return nil
}

func parseByDay(value string) ([]byDay, error) {
	days := make([]byDay, 0)
	seen := map[string]bool{}
	for _, item := range strings.Split(value, ",") {
		item = strings.TrimSpace(item)
		if seen[item] {
			return nil, ruleError("byday", "BYDAY value %s appears twice", item)
		}
		seen[item] = true
		weekdayName := item
		ordinal := 0
		if len(item) > 2 {
			if _, err := strconv.Atoi(item[:len(item)-2]); err == nil {
				ordinal, _ = strconv.Atoi(item[:len(item)-2])
				weekdayName = item[len(item)-2:]
			}
		}
		weekday, ok := rruleWeekdays[weekdayName]
		if !ok {
			return nil, ruleError("byday", "BYDAY value %q is not a weekday", item)
		}
		days = append(days, byDay{Ordinal: ordinal, Weekday: weekday})
	}
	if len(days) == 0 {
		return nil, ruleError("byday", "BYDAY must not be empty")
	}
	return days, nil
}

func validateRule(rule *RRule) error {
	if !RRuleFrequencies[rule.Freq] {
		return ruleError("freq", "FREQ must be one of MINUTELY, HOURLY, DAILY, WEEKLY, MONTHLY, YEARLY")
	}
	if rule.Count > 0 && rule.Until != nil {
		return ruleError("count", "COUNT and UNTIL cannot both be set")
	}
	if rule.Freq == "MINUTELY" || rule.Freq == "HOURLY" {
		if len(rule.BySecond)+len(rule.ByMinute)+len(rule.ByHour)+len(rule.ByMonthDay)+len(rule.ByDay)+len(rule.ByMonth)+len(rule.ByYearDay)+len(rule.ByWeekNo)+len(rule.BySetPos) > 0 {
			return ruleError("rrule", "%s rules accept no BY parts", rule.Freq)
		}
	}
	if len(rule.ByMonthDay) > 0 && rule.Freq != "MONTHLY" && rule.Freq != "YEARLY" {
		return ruleError("bymonthday", "BYMONTHDAY requires FREQ=MONTHLY or FREQ=YEARLY")
	}
	if len(rule.ByDay) > 0 {
		for _, day := range rule.ByDay {
			if day.Ordinal != 0 && rule.Freq != "MONTHLY" && rule.Freq != "YEARLY" {
				return ruleError("byday", "an ordinal BYDAY requires FREQ=MONTHLY or FREQ=YEARLY")
			}
		}
	}
	if len(rule.ByYearDay) > 0 && rule.Freq != "YEARLY" {
		return ruleError("byyearday", "BYYEARDAY requires FREQ=YEARLY")
	}
	if len(rule.ByWeekNo) > 0 && rule.Freq != "YEARLY" {
		return ruleError("byweekno", "BYWEEKNO requires FREQ=YEARLY")
	}
	if len(rule.ByWeekNo) > 0 && len(rule.ByDay) > 0 {
		for _, day := range rule.ByDay {
			if day.Ordinal != 0 {
				return ruleError("byday", "an ordinal BYDAY cannot combine with BYWEEKNO")
			}
		}
	}
	if len(rule.BySetPos) > 0 && len(rule.BySecond)+len(rule.ByMinute)+len(rule.ByHour)+len(rule.ByMonthDay)+len(rule.ByDay)+len(rule.ByMonth)+len(rule.ByYearDay)+len(rule.ByWeekNo) == 0 {
		return ruleError("bysetpos", "BYSETPOS requires another BY part")
	}
	return nil
}

// NextOccurrence returns the first occurrence strictly after `after`, and false
// when the rule is exhausted or the bound is not reachable.
func (r *RRule) NextOccurrence(after time.Time) (time.Time, bool) {
	count := 0
	for _, occurrence := range r.occurrences(0, 512) {
		if occurrence.After(after) {
			return occurrence, true
		}
		count++
		if count > 4096 {
			break
		}
	}
	return time.Time{}, false
}

// occurrences enumerates from the start, honoring COUNT and UNTIL.
func (r *RRule) occurrences(limit int, max int) []time.Time {
	out := make([]time.Time, 0, 16)
	seen := 0
	period := 0
	for len(out) < max && period < 100000 {
		candidates := r.periodCandidates(period)
		period++
		if len(candidates) > maxPeriodCandidates {
			return out
		}
		sort.Slice(candidates, func(i, j int) bool { return candidates[i].Before(candidates[j]) })
		if len(r.BySetPos) > 0 {
			candidates = selectSetPositions(candidates, r.BySetPos)
		}
		for _, wall := range candidates {
			candidate, ok := r.resolveWall(wall)
			if !ok || candidate.Before(r.Start) {
				continue
			}
			if r.Until != nil && candidate.After(*r.Until) {
				return out
			}
			seen++
			if r.Count > 0 && seen > r.Count {
				return out
			}
			out = append(out, candidate)
			if limit > 0 && len(out) >= limit {
				return out
			}
		}
	}
	return out
}

func selectSetPositions(candidates []time.Time, positions []int) []time.Time {
	selected := make([]time.Time, 0, len(positions))
	seen := map[int]bool{}
	for _, position := range positions {
		index := position - 1
		if position < 0 {
			index = len(candidates) + position
		}
		if index < 0 || index >= len(candidates) || seen[index] {
			continue
		}
		seen[index] = true
		selected = append(selected, candidates[index])
	}
	sort.Slice(selected, func(i, j int) bool { return selected[i].Before(selected[j]) })
	return selected
}

// periodCandidates expands one FREQ period into wall-time instants.
func (r *RRule) periodCandidates(period int) []time.Time {
	switch r.Freq {
	case "MINUTELY":
		return r.stepCandidates(r.StartWall.Add(time.Duration(period*r.Interval) * time.Minute))
	case "HOURLY":
		return r.stepCandidates(r.StartWall.Add(time.Duration(period*r.Interval) * time.Hour))
	case "DAILY":
		return r.stepCandidates(r.StartWall.AddDate(0, 0, period*r.Interval))
	case "WEEKLY":
		return r.weeklyCandidates(period)
	case "MONTHLY":
		return r.monthlyCandidates(period)
	default:
		return r.yearlyCandidates(period)
	}
}

// stepCandidates returns the period's instant with HRES applied.
func (r *RRule) stepCandidates(wall time.Time) []time.Time {
	hours := []int{wall.Hour()}
	minutes := []int{wall.Minute()}
	seconds := []int{wall.Second()}
	if len(r.ByHour) > 0 {
		hours = r.ByHour
	}
	if len(r.ByMinute) > 0 {
		minutes = r.ByMinute
	}
	if len(r.BySecond) > 0 {
		seconds = r.BySecond
	}
	out := make([]time.Time, 0, len(hours)*len(minutes)*len(seconds))
	for _, hour := range hours {
		for _, minute := range minutes {
			for _, second := range seconds {
				out = append(out, time.Date(wall.Year(), wall.Month(), wall.Day(), hour, minute, second, 0, time.UTC))
			}
		}
	}
	return out
}

func (r *RRule) weeklyCandidates(period int) []time.Time {
	weekStart := startOfWeek(r.StartWall, r.WKST).AddDate(0, 0, 7*period*r.Interval)
	days := make([]time.Weekday, 0, 7)
	if len(r.ByDay) > 0 {
		for _, day := range r.ByDay {
			days = append(days, day.Weekday)
		}
	} else {
		days = append(days, r.StartWall.Weekday())
	}
	out := make([]time.Time, 0)
	for offset := 0; offset < 7; offset++ {
		day := weekStart.AddDate(0, 0, offset)
		for _, wanted := range days {
			if day.Weekday() != wanted {
				continue
			}
			wall := time.Date(day.Year(), day.Month(), day.Day(), r.StartWall.Hour(), r.StartWall.Minute(), r.StartWall.Second(), 0, time.UTC)
			out = append(out, r.stepCandidates(wall)...)
		}
	}
	return out
}

func (r *RRule) monthlyCandidates(period int) []time.Time {
	first := time.Date(r.StartWall.Year(), r.StartWall.Month(), 1, 0, 0, 0, 0, time.UTC).AddDate(0, period*r.Interval, 0)
	days := r.monthDays(first.Year(), first.Month())
	kinds := make([]int, 0)
	for _, day := range days {
		if len(r.ByMonthDay) == 0 && len(r.ByDay) == 0 && day == r.StartWall.Day() {
			kinds = append(kinds, day)
			continue
		}
		if len(r.ByMonthDay) > 0 && monthDayMatches(day, daysInMonth(first.Year(), first.Month()), r.ByMonthDay) {
			kinds = append(kinds, day)
			continue
		}
		if len(r.ByDay) > 0 && weekdayMatches(time.Date(first.Year(), first.Month(), day, 0, 0, 0, 0, time.UTC), r.ByDay, first.Year(), first.Month()) {
			kinds = append(kinds, day)
		}
	}
	out := make([]time.Time, 0, len(kinds))
	for _, day := range kinds {
		wall := time.Date(first.Year(), first.Month(), day, r.StartWall.Hour(), r.StartWall.Minute(), r.StartWall.Second(), 0, time.UTC)
		out = append(out, r.stepCandidates(wall)...)
	}
	return out
}

func (r *RRule) yearlyCandidates(period int) []time.Time {
	year := r.StartWall.Year() + period*r.Interval
	months := r.ByMonth
	if len(months) == 0 {
		months = []int{int(r.StartWall.Month())}
	}
	out := make([]time.Time, 0)
	for _, month := range months {
		days := r.monthDays(year, time.Month(month))
		for _, day := range days {
			date := time.Date(year, time.Month(month), day, 0, 0, 0, 0, time.UTC)
			if len(r.ByMonthDay) > 0 && !monthDayMatches(day, daysInMonth(year, time.Month(month)), r.ByMonthDay) {
				continue
			}
			if len(r.ByDay) > 0 && !weekdayMatches(date, r.ByDay, year, time.Month(month)) {
				continue
			}
			if len(r.ByMonthDay) == 0 && len(r.ByDay) == 0 && day != r.StartWall.Day() {
				continue
			}
			if len(r.ByYearDay) > 0 && !yearDayMatches(date, year, r.ByYearDay) {
				continue
			}
			wall := time.Date(year, time.Month(month), day, r.StartWall.Hour(), r.StartWall.Minute(), r.StartWall.Second(), 0, time.UTC)
			out = append(out, r.stepCandidates(wall)...)
		}
	}
	return out
}

func (r *RRule) monthDays(year int, month time.Month) []int {
	total := daysInMonth(year, month)
	days := make([]int, 0, total)
	for day := 1; day <= total; day++ {
		days = append(days, day)
	}
	return days
}

// resolveWall converts a wall pseudo-time to an instant, skipping a local time
// that does not exist and choosing the earlier instant on an overlap.
func (r *RRule) resolveWall(wall time.Time) (time.Time, bool) {
	local := time.Date(wall.Year(), wall.Month(), wall.Day(), wall.Hour(), wall.Minute(), wall.Second(), 0, r.Loc)
	if local.Hour() != wall.Hour() || local.Minute() != wall.Minute() || local.Day() != wall.Day() {
		return time.Time{}, false
	}
	return local.UTC(), true
}

func startOfWeek(value time.Time, wkst time.Weekday) time.Time {
	offset := (int(value.Weekday()) - int(wkst) + 7) % 7
	return time.Date(value.Year(), value.Month(), value.Day(), 0, 0, 0, 0, time.UTC).AddDate(0, 0, -offset)
}

func daysInMonth(year int, month time.Month) int {
	return time.Date(year, month+1, 0, 0, 0, 0, 0, time.UTC).Day()
}

func monthDayMatches(day, total int, wanted []int) bool {
	for _, value := range wanted {
		if value > 0 && value == day {
			return true
		}
		if value < 0 && total+value+1 == day {
			return true
		}
	}
	return false
}

func yearDayMatches(date time.Time, year int, wanted []int) bool {
	index := date.YearDay()
	total := 365
	if time.Date(year, 12, 31, 0, 0, 0, 0, time.UTC).YearDay() == 366 {
		total = 366
	}
	for _, value := range wanted {
		if value > 0 && value == index {
			return true
		}
		if value < 0 && total+value+1 == index {
			return true
		}
	}
	return false
}

// weekdayMatches applies BYDAY, including ordinals within the month or year.
func weekdayMatches(date time.Time, days []byDay, year int, month time.Month) bool {
	for _, day := range days {
		if date.Weekday() != day.Weekday {
			continue
		}
		if day.Ordinal == 0 {
			return true
		}
		if day.Ordinal > 0 {
			index := (date.Day()-1)/7 + 1
			if index == day.Ordinal {
				return true
			}
			continue
		}
		remaining := daysInMonth(year, month) - date.Day()
		if remaining/7+1 == -day.Ordinal {
			return true
		}
	}
	return false
}
