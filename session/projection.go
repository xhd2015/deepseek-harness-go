package session

import "encoding/json"

// ProjectionBaseline mirrors SessionProjectionBaseline: the projection values
// at one exact event cursor.
type ProjectionBaseline struct {
	AsOfSeq int64          `json:"asOfSeq"`
	Values  map[string]any `json:"values"`
}

// Baseline folds the durable events into projection values. Values the client
// may omit are omitted here too rather than guessed.
func Baseline(header Header, events []Event) ProjectionBaseline {
	fold := newBaselineFold(header)
	for _, event := range events {
		fold.apply(event)
	}
	return fold.value(fold.entry.LastSeq)
}

type baselineFold struct {
	entry        ListEntry
	questions    questionsFold
	todos        any
	autoContinue bool
}

func newBaselineFold(header Header) baselineFold {
	return baselineFold{
		entry:     ListEntry{Header: header, LastSeq: -1, UpdatedAt: header.CreatedAt, Blank: true},
		questions: newQuestionsFold(),
	}
}

func (f *baselineFold) apply(event Event) {
	f.entry.applySummary(event)
	f.questions.apply(event)
	switch event.Type {
	case EventTurnStart:
		f.todos = nil
	case EventTodoWrite:
		var data struct {
			Todos any `json:"todos"`
		}
		if json.Unmarshal(event.Data, &data) == nil {
			f.todos = data.Todos
		}
	case ThinkingCapAutoContinueEvent:
		var data struct {
			Enabled bool `json:"enabled"`
		}
		if json.Unmarshal(event.Data, &data) == nil {
			f.autoContinue = data.Enabled
		}
	}
}

func (f *baselineFold) value(asOfSeq int64) ProjectionBaseline {
	entry := f.entry
	values := map[string]any{}

	if entry.Title != "" {
		values["title"] = entry.Title
	}
	var lastPromptAt any
	if entry.LastPromptAt != nil {
		lastPromptAt = *entry.LastPromptAt
	}
	values["sessionListMetadata"] = map[string]any{
		"blank":        entry.Blank,
		"lastPromptAt": lastPromptAt,
	}
	// The projection face always exists: a Session with no selection yet still
	// reports the fold's initial view. The web client treats a missing face as
	// "projections are still loading" and never enables the composer.
	var next, lastUsed any
	if entry.ModelSelection != nil {
		next = entry.ModelSelection
	}
	if entry.LastUsed != nil {
		lastUsed = entry.LastUsed
	}
	values["modelSelection"] = map[string]any{
		"lastUsed": lastUsed,
		"next":     next,
	}
	values["todos"] = f.todos
	values[QuestionProjectionKey] = f.questions.value()
	values[ThinkingCapProjectionKey] = f.autoContinue
	return ProjectionBaseline{AsOfSeq: asOfSeq, Values: values}
}

// SummaryProjections returns the list-row hint block for a cold session.
func SummaryProjections(entry ListEntry) map[string]any {
	values := map[string]any{
		"title": entry.DisplayTitle(),
	}
	var lastPromptAt any
	if entry.LastPromptAt != nil {
		lastPromptAt = *entry.LastPromptAt
	}
	values["sessionListMetadata"] = map[string]any{
		"blank":        entry.Blank,
		"lastPromptAt": lastPromptAt,
	}
	var next, lastUsed any
	if entry.ModelSelection != nil {
		next = entry.ModelSelection
	}
	if entry.LastUsed != nil {
		lastUsed = entry.LastUsed
	}
	values["modelSelection"] = map[string]any{
		"lastUsed": lastUsed,
		"next":     next,
	}
	return map[string]any{
		"kind":    "cached",
		"asOfSeq": entry.LastSeq,
		"values":  values,
	}
}

// baselineState stores derived values only. The events remain in the log.
type baselineState struct {
	Entry        ListEntry
	Order        []string
	Pending      map[string]map[string]any
	Settled      []any
	Timed        bool
	Todos        any
	AutoContinue bool
}

func (f *baselineFold) encode() ([]byte, error) {
	return json.Marshal(baselineState{
		Entry: f.entry, Order: f.questions.order, Pending: f.questions.pending,
		Settled: f.questions.settled, Timed: f.questions.timed,
		Todos: f.todos, AutoContinue: f.autoContinue,
	})
}

func decodeBaseline(raw []byte) (baselineFold, error) {
	var state baselineState
	if err := json.Unmarshal(raw, &state); err != nil {
		return baselineFold{}, err
	}
	return baselineFold{
		entry: state.Entry, todos: state.Todos, autoContinue: state.AutoContinue,
		questions: questionsFold{
			order: state.Order, pending: state.Pending, settled: state.Settled, timed: state.Timed,
		},
	}, nil
}

func (f *baselineFold) needsData(kind string) bool {
	switch kind {
	case EventRequestHeader, EventSessionTitle, EventModelSelection, EventTodoWrite, EventTurnStart, ThinkingCapAutoContinueEvent:
		return true
	case EventToolCall:
		return f.questions.timed
	case EventUserMessage, EventToolResult:
		return len(f.questions.pending) != 0
	default:
		return false
	}
}
