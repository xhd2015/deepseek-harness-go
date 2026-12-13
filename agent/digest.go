package agent

import (
	"crypto/md5"
	"encoding/base64"
	"fmt"
	"io"
	"os"
	"strings"
)

// File digests: an opaque, cheap fingerprint of a file's bytes, carried from a
// read (or an earlier edit) back into a later mutation.
//
// The value is a hint, never an authority. Nothing rejects a mutation because a
// digest disagrees -- the edit still applies, and the result says the file
// changed since that reading. That is deliberate: a model may have looked at the
// file through any tool at all, and a backend that cannot see how it read cannot
// decide whether it may write. What it can do is notice the bytes moved and say
// so.
//
// The spelling is stable and the algorithm is not: `fd1_` is the digest's format
// version, not the name of a hash, so a future change of algorithm becomes
// `fd2_` whose older values simply stop matching (a warning, not an error). The
// model-facing contract is "opaque string"; nothing tells a caller how to build
// one, which is what keeps a model from guessing a value instead of passing the
// one it was given.
const (
	fileDigestPrefix = "fd1_"
	// fileDigestMaxBytes bounds the work one digest may cost. Above it the field
	// is omitted rather than silently expensive: a caller then reads a file whose
	// digest it cannot verify, and the result says exactly that.
	fileDigestMaxBytes = 32 << 20
)

// fileDigestOfBytes computes the digest of an in-memory file image.
func fileDigestOfBytes(content []byte) string {
	if len(content) > fileDigestMaxBytes {
		return ""
	}
	sum := md5.Sum(content)
	return fileDigestPrefix + base64.RawURLEncoding.EncodeToString(sum[:])
}

// fileDigestOfFile computes the digest by streaming the file, so a large file
// costs no memory. It rewinds before and after, leaving the reader where a caller
// expects it.
//
// md5 is a content fingerprint for staleness hints, never a security primitive:
// a caller that can rewrite the file can rewrite what the next reader sees, and
// no access decision rests on this value.
func fileDigestOfFile(file *os.File, size int64) (string, error) {
	if size > fileDigestMaxBytes {
		return "", nil
	}
	if _, err := file.Seek(0, io.SeekStart); err != nil {
		return "", err
	}
	hash := md5.New()
	if _, err := io.Copy(hash, file); err != nil {
		return "", err
	}
	if _, err := file.Seek(0, io.SeekStart); err != nil {
		return "", err
	}
	return fileDigestPrefix + base64.RawURLEncoding.EncodeToString(hash.Sum(nil)), nil
}

// fileDigestOfPath computes the digest of a path, or "" when it cannot: an
// absent file, a directory, an unreadable file, or one above the size bound.
func fileDigestOfPath(path string) string {
	file, err := os.Open(path)
	if err != nil {
		return ""
	}
	defer file.Close()
	info, err := file.Stat()
	if err != nil || !info.Mode().IsRegular() {
		return ""
	}
	digest, err := fileDigestOfFile(file, info.Size())
	if err != nil {
		return ""
	}
	return digest
}

// fileDigestMismatch reports whether a caller-supplied digest disagrees with the
// bytes this mutation is about to replace. verified is false when the question
// cannot be answered: no digest was supplied, or the file is above the bound.
func fileDigestMismatch(supplied, actual string) (mismatched bool, verified bool) {
	if strings.TrimSpace(supplied) == "" || actual == "" {
		return false, false
	}
	return supplied != actual, true
}

// fileDigestSizeText renders a byte count for a model-facing warning.
func fileDigestSizeText(size int64) string {
	switch {
	case size < 1024:
		return fmt.Sprintf("%d B", size)
	case size < 1<<20:
		return strings.TrimSuffix(fmt.Sprintf("%.1f", float64(size)/1024), ".0") + " KiB"
	case size < 1<<30:
		return strings.TrimSuffix(fmt.Sprintf("%.1f", float64(size)/(1<<20)), ".0") + " MiB"
	default:
		return strings.TrimSuffix(fmt.Sprintf("%.1f", float64(size)/(1<<30)), ".0") + " GiB"
	}
}

// fileDigestOmittedText explains a missing value where a reader will look for it:
// beside the field that did not arrive, so "no warning" is never read as "no
// change".
func fileDigestOmittedText(size int64) string {
	return "file_digest omitted: file is " + fileDigestSizeText(size) + ", above the " +
		fileDigestSizeText(fileDigestMaxBytes) + " digest limit"
}

// Digest statuses, as the structured half of a mutation result reports them. The
// text carries the same information; this is what a client or a metric reads.
const (
	digestStatusAbsent     = "absent"
	digestStatusMatched    = "matched"
	digestStatusMismatched = "mismatched"
	digestStatusUnverified = "unverified"
)

// The three warnings a mutation can carry, verbatim: the model is told what to
// do about a file it may not have seen, or may have seen an older version of.
const (
	digestWarningSuggested  = "it is suggested to read the file before editing it."
	digestWarningMismatched = "the file may have been changed from last read or edit, check the content to ensure the edition is correct."
)

// digestVerdict decides one mutation's warning and status from what the caller
// supplied and what the file actually held.
//
// Nothing here can refuse the mutation: a missing digest only earns an
// instruction, a disagreeing one only earns a caution, and a file too large to
// fingerprint says so instead of pretending it was checked.
func digestVerdict(supplied, actual string, size int64) (warning, status string) {
	if strings.TrimSpace(supplied) == "" {
		return digestWarningSuggested, digestStatusAbsent
	}
	if actual == "" {
		return "file_digest was not verified (" + fileDigestSizeText(size) + " is above the " +
			fileDigestSizeText(fileDigestMaxBytes) + " digest limit).", digestStatusUnverified
	}
	if supplied == actual {
		return "", digestStatusMatched
	}
	return digestWarningMismatched, digestStatusMismatched
}

// fileDigestTag renders a digest the way the model meets it. The hint is the
// point: an optional field whose purpose is only described in prose is a field a
// model does not pass, and a digest nobody passes can never report a change.
func fileDigestTag(digest string) string {
	if digest == "" {
		return ""
	}
	return fmt.Sprintf("<file_digest hint=\"pass to edit\">%s</file_digest>\n", digest)
}

// mutationDocument frames a mutation's answer the way a read frames one:
// path, type, digest, content, then the warning when there is one. Carrying the
// new digest back is what lets the next edit skip a read.
func mutationDocument(target, summary, digest, warning string) string {
	var out strings.Builder
	fmt.Fprintf(&out, "<path>%s</path>\n<type>file</type>\n", target)
	out.WriteString(fileDigestTag(digest))
	fmt.Fprintf(&out, "<content>\n%s\n</content>", summary)
	if warning != "" {
		fmt.Fprintf(&out, "\n<warning>%s</warning>", warning)
	}
	return out.String()
}

// failureDocument frames a mutation that did not happen: the reason, then the
// same warning a success would have carried. A digest that disagrees is often
// the explanation for a missing old_string, so a failure is where the caution is
// worth the most.
func failureDocument(reason, warning string) string {
	if warning == "" {
		return reason
	}
	return reason + "\n<warning>" + warning + "</warning>"
}

// digestMeta is the structured half of a mutation result.
func digestMeta(digest, status string, changed bool) map[string]any {
	meta := map[string]any{"digest_status": status}
	if digest != "" {
		meta["file_digest"] = digest
	}
	return meta
}
