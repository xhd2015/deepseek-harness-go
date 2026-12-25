package llm

import (
	"context"
	"net/http"
	"net/http/httptest"
	"testing"
)

// TestProviderErrorCodeDoesNotReplaceStatusClassification pins the llm-proxy
// incident: a reverse-proxy reset arrives as HTTP 502 with
// error.code "upstream_reset". The provider code is diagnostic, while the HTTP
// status still classifies the failure as SERVER, so the default retry policy
// repeats it. A provider code this package acts on keeps its canonical name.
func TestProviderErrorCodeDoesNotReplaceStatusClassification(t *testing.T) {
	cases := []struct {
		name             string
		status           int
		body             string
		wantCode         string
		wantProviderCode string
		wantOffload      int
		wantRetryable    bool
	}{
		{
			name:             "proxy reset 502",
			status:           http.StatusBadGateway,
			body:             `{"error":{"message":"llm-proxy provider compass-api: connection reset by 127.0.0.1:31120: read: connection reset by peer","type":"proxy_error","code":"upstream_reset"}}`,
			wantCode:         "SERVER",
			wantProviderCode: "upstream_reset",
			wantRetryable:    true,
		},
		{
			name:             "provider refusal 400",
			status:           http.StatusBadRequest,
			body:             `{"error":{"code":"invalid_encrypted_content","message":"The encrypted content for item rs_1 could not be verified."}}`,
			wantCode:         "INVALID_REQUEST",
			wantProviderCode: "invalid_encrypted_content",
		},
		{
			name:             "canonical provider condition",
			status:           http.StatusBadRequest,
			body:             `{"error":{"code":"IMAGE_OFFLOAD_REQUIRED","message":"too many images","offloadImages":2}}`,
			wantCode:         "IMAGE_OFFLOAD_REQUIRED",
			wantProviderCode: "IMAGE_OFFLOAD_REQUIRED",
			wantOffload:      2,
		},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
				w.Header().Set("Content-Type", "application/json")
				w.WriteHeader(tc.status)
				_, _ = w.Write([]byte(tc.body))
			}))
			defer server.Close()

			client := New(Config{BaseURL: server.URL, APIKey: "k", Model: "m"})
			_, err := client.Stream(context.Background(), Request{
				Messages: []Message{{Role: "user", Content: "hi"}},
			}, nil)
			failure := failureOfErr(t, err)
			if failure.Code != tc.wantCode {
				t.Fatalf("code = %q, want %q", failure.Code, tc.wantCode)
			}
			if failure.ProviderCode != tc.wantProviderCode {
				t.Fatalf("provider code = %q, want %q", failure.ProviderCode, tc.wantProviderCode)
			}
			if failure.OffloadImages != tc.wantOffload {
				t.Fatalf("offload images = %d, want %d", failure.OffloadImages, tc.wantOffload)
			}
			if got := DefaultRetryPolicy().Retryable(failure.Code); got != tc.wantRetryable {
				t.Fatalf("default policy retryable(code=%q) = %v, want %v", failure.Code, got, tc.wantRetryable)
			}
			if got := failure.Retryable(DefaultRetryPolicy()); got != tc.wantRetryable {
				t.Fatalf("failure retryable = %v, want %v", got, tc.wantRetryable)
			}
		})
	}
}
