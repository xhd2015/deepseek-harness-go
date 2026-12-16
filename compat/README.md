# Compatibility proof

A separate module so the parent `go.mod` never depends on `agent-pro`. It proves
the contract from both ends:

- `agent-pro`'s independent DSH reader lists, inspects and folds sessions this
  backend writes.
- `agent-pro`'s own `web.Client` creates, drafts, selects a model on, and queries
  a session served by this backend over HTTP.

Run the tests against the published agent-pro version in `go.mod`:

```sh
(cd compat && go test ./...)
```

To test local agent-pro changes, run `wrk --bring agent-pro` at the repository root before running the tests.
