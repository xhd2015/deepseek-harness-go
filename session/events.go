package session

import "github.com/xhd2015/agent-pro/agent/dsh/sessionformat"

// The DSH event vocabulary, compaction event types, turn-end reasons and the
// known/surface event sets live in the shared DSH session format core
// (agent-pro/agent/dsh/sessionformat). These aliases keep this package's API
// unchanged.

const (
	EventPermissionPreset        = sessionformat.EventPermissionPreset
	EventSandboxMode             = sessionformat.EventSandboxMode
	EventApprovalPolicy          = sessionformat.EventApprovalPolicy
	EventApprovalAsked           = sessionformat.EventApprovalAsked
	EventApprovalDecided         = sessionformat.EventApprovalDecided
	EventQuestionInterrupted     = sessionformat.EventQuestionInterrupted
	EventModelSelection          = sessionformat.EventModelSelection
	EventAgentPreset             = sessionformat.EventAgentPreset
	EventRequestHeader           = sessionformat.EventRequestHeader
	EventRequestContext          = sessionformat.EventRequestContext
	EventRequestFrame            = sessionformat.EventRequestFrame
	EventTurnStart               = sessionformat.EventTurnStart
	EventTurnEnd                 = sessionformat.EventTurnEnd
	EventStepStart               = sessionformat.EventStepStart
	EventStepEnd                 = sessionformat.EventStepEnd
	EventUserMessage             = sessionformat.EventUserMessage
	EventSystemMessage           = sessionformat.EventSystemMessage
	EventAssistantMessage        = sessionformat.EventAssistantMessage
	EventAssistantAttempt        = sessionformat.EventAssistantAttempt
	EventToolCall                = sessionformat.EventToolCall
	EventWorkingDirectoryChange  = sessionformat.EventWorkingDirectoryChange
	EventToolResult              = sessionformat.EventToolResult
	EventMessageEdit             = sessionformat.EventMessageEdit
	EventSessionTitle            = sessionformat.EventSessionTitle
	EventSessionEndSeed          = sessionformat.EventSessionEndSeed
	EventAgentInboxSpliced       = sessionformat.EventAgentInboxSpliced
	EventWorkingDirectory        = sessionformat.EventWorkingDirectory
	EventTodoWrite               = sessionformat.EventTodoWrite
	EventCommandRun              = sessionformat.EventCommandRun
	EventCommandDone             = sessionformat.EventCommandDone
	EventJobRegistered           = sessionformat.EventJobRegistered
	EventJobSettled              = sessionformat.EventJobSettled
	EventLlmRetry                = sessionformat.EventLlmRetry
	EventLlmRetryStarted         = sessionformat.EventLlmRetryStarted
	EventDeliverablesPresented   = sessionformat.EventDeliverablesPresented
	EventImageOffload            = sessionformat.EventImageOffload
	EventSourceDeliveryAccepted  = sessionformat.EventSourceDeliveryAccepted
	EventSessionTitleLlmRequest  = sessionformat.EventSessionTitleLlmRequest
	EventSessionTitleLlmResponse = sessionformat.EventSessionTitleLlmResponse
	EventWebSearchLlmRequest     = sessionformat.EventWebSearchLlmRequest
	ThinkingCapAutoContinueEvent = sessionformat.ThinkingCapAutoContinueEvent
	EventCompactionStart         = sessionformat.EventCompactionStart
	EventCompactionSummary       = sessionformat.EventCompactionSummary
	EventCompactionPrune         = sessionformat.EventCompactionPrune
	EventCompactionEnd           = sessionformat.EventCompactionEnd
	EventGoalChange              = sessionformat.EventGoalChange
	TurnCompleted                = sessionformat.TurnCompleted
	TurnAborted                  = sessionformat.TurnAborted
	TurnError                    = sessionformat.TurnError
	TurnForked                   = sessionformat.TurnForked
	TurnMaxTokens                = sessionformat.TurnMaxTokens
)

// KnownEventTypes is the vocabulary this build interprets.
var KnownEventTypes = sessionformat.KnownEventTypes

// SurfaceEventTypes are the event types DSH treats as model-visible surface
// nodes and that may carry a surfaceOp.
var SurfaceEventTypes = sessionformat.SurfaceEventTypes
