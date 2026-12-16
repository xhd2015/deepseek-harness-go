# AGENTS.md

## Session projections

Derive session state from the durable event log. Prefer extending an existing incremental projection in the session's `sink/` over replaying history on each read or keeping another copy in memory. Reuse the agent-pro consumer cursor and the existing SQLite transaction when adding fields or queries.

Bump the affected projection's version when its persisted fields, reduction rules, or interpretation change. A missing or mismatched version must trigger a rebuild from the durable log, with the rebuilt data and its cursor committed together. Keep projection versions independent of the durable log format version.

Exercise old-version replay, incremental catch-up, and rebuild after cache deletion when changing a projection.
