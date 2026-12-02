package llm

// How many images, and how many image bytes, one request may carry.
//
// DSH bounds every connection rather than hoping the provider does
// (packages/llm/llm-deepseek/src/defaults.ts): a request that exceeds the budget is
// sent with its oldest images replaced by a placeholder that says so. The numbers
// below are its defaults; a route may declare its own.

import (
	"encoding/base64"
	"fmt"
	"strings"
)

const (
	// DefaultMaxImagesPerRequest is how many images may travel in one request.
	DefaultMaxImagesPerRequest = 600
	// DefaultMaxInlineRequestImageBytes is the inline byte budget (20 MiB).
	DefaultMaxInlineRequestImageBytes int64 = 20 << 20
	// DefaultImageOffloadCountQuantum rounds an image count up to a step, so one
	// request does not offload a single image and immediately need another.
	DefaultImageOffloadCountQuantum = 20
	// DefaultImageOffloadByteQuantum rounds a byte excess up to 64 MiB. It belongs to
	// the raw representation, where a request carries at most
	// DefaultMaxRequestFilesBytes. This backend sends images inline (base64), so the
	// inline quantum below is the one the default budget uses.
	DefaultImageOffloadByteQuantum int64 = 64 << 20
	// DefaultInlineImageOffloadByteQuantum rounds an inline excess up to 10 MiB.
	//
	// DSH pairs each representation with its own ceiling and quantum
	// (packages/llm/llm-deepseek/src/images.ts): raw is 128 MiB with a 64 MiB
	// quantum, inline is 20 MiB with a 10 MiB quantum. Using the raw quantum against
	// an inline budget rounds a 4 MiB overflow up to 64 MiB and offloads every image
	// instead of the oldest one.
	DefaultInlineImageOffloadByteQuantum int64 = 10 << 20
)

// ImageBudget is the per-request image allowance.
type ImageBudget struct {
	MaxImages    int
	MaxBytes     int64
	CountQuantum int
	ByteQuantum  int64
}

// DefaultImageBudget returns DSH's defaults.
func DefaultImageBudget() ImageBudget {
	return ImageBudget{
		MaxImages:    DefaultMaxImagesPerRequest,
		MaxBytes:     DefaultMaxInlineRequestImageBytes,
		CountQuantum: DefaultImageOffloadCountQuantum,
		ByteQuantum:  DefaultInlineImageOffloadByteQuantum,
	}
}

// WithDefaults fills unset fields from the defaults, so a route can declare one.
func (b ImageBudget) WithDefaults() ImageBudget {
	d := DefaultImageBudget()
	if b.MaxImages > 0 {
		d.MaxImages = b.MaxImages
	}
	if b.MaxBytes > 0 {
		d.MaxBytes = b.MaxBytes
	}
	if b.CountQuantum > 0 {
		d.CountQuantum = b.CountQuantum
	}
	if b.ByteQuantum > 0 {
		d.ByteQuantum = b.ByteQuantum
	}
	// The invariant DSH enforces when it loads a budget
	// (packages/llm/llm-deepseek/src/config.ts): a quantum can never exceed the
	// budget it is rounding. A larger one would round any overflow past the ceiling
	// and offload everything, so it is clamped rather than trusted.
	if d.ByteQuantum > d.MaxBytes {
		d.ByteQuantum = d.MaxBytes
	}
	if d.CountQuantum > d.MaxImages {
		d.CountQuantum = d.MaxImages
	}
	return d
}

// Validate reports a budget that breaks DSH's invariant: a quantum larger than the
// budget it rounds. Callers that accept a declared budget from a file report this
// instead of silently clamping what the file asked for.
func (b ImageBudget) Validate() error {
	resolved := b.WithDefaults()
	if b.MaxBytes > 0 && b.ByteQuantum > b.MaxBytes {
		return fmt.Errorf("image budget: byteQuantum (%d) exceeds maxBytes (%d)", b.ByteQuantum, b.MaxBytes)
	}
	if b.MaxImages > 0 && b.CountQuantum > b.MaxImages {
		return fmt.Errorf("image budget: countQuantum (%d) exceeds maxImages (%d)", b.CountQuantum, b.MaxImages)
	}
	_ = resolved
	return nil
}

// RequiredImageOffload returns how many of the oldest images must be replaced for a
// request to fit the budget.
//
// It is DSH's offloadedImagePrefixCount: take the count and byte excesses, round each
// up to its quantum so the next request does not immediately need another offload,
// then walk the images oldest-first until both targets are met. The oldest go first
// because the newest image is the one the reader just sent.
func RequiredImageOffload(lengths []int64, budget ImageBudget) int {
	if len(lengths) == 0 {
		return 0
	}
	budget = budget.WithDefaults()
	total := int64(0)
	for _, length := range lengths {
		total += length
	}
	excessCount := 0
	if budget.MaxImages > 0 && len(lengths) > budget.MaxImages {
		excessCount = len(lengths) - budget.MaxImages
	}
	var excessBytes int64
	if budget.MaxBytes > 0 && total > budget.MaxBytes {
		excessBytes = total - budget.MaxBytes
	}
	if excessCount == 0 && excessBytes == 0 {
		return 0
	}
	countQuantum := budget.CountQuantum
	if countQuantum <= 0 {
		countQuantum = 1
	}
	byteQuantum := budget.ByteQuantum
	if byteQuantum <= 0 {
		byteQuantum = 1
	}
	removeCount := 0
	if excessCount > 0 {
		removeCount = ((excessCount + countQuantum - 1) / countQuantum) * countQuantum
	}
	var removeBytes int64
	if excessBytes > 0 {
		removeBytes = ((excessBytes + byteQuantum - 1) / byteQuantum) * byteQuantum
	}
	count := 0
	var removed int64
	for _, length := range lengths {
		byteTargetMet := removeBytes == 0 ||
			(byteQuantum == 1 && removed >= removeBytes) ||
			(byteQuantum != 1 && removed > removeBytes)
		if count >= removeCount && byteTargetMet {
			break
		}
		removed += length
		count++
	}
	return count
}

// InlineImageBytes is what one image costs in a request: the base64 length of its
// payload, which is what actually travels.
func InlineImageBytes(image Image) int64 {
	if len(image.Data) == 0 {
		return 0
	}
	return int64(base64.StdEncoding.EncodedLen(len(image.Data)))
}

// OffloadedImageText is the placeholder that stands in for an omitted image. It
// names what was dropped and how to recover it, because a model that is told only
// "image omitted" cannot ask for the right thing back.
func OffloadedImageText(image Image) string {
	identity := strings.TrimSpace(image.Name)
	if identity == "" {
		identity = "attachment"
	}
	if image.MediaType != "" {
		identity = fmt.Sprintf("%s (%s, %d bytes)", identity, image.MediaType, len(image.Data))
	}
	return "[" + "image omitted to fit request image limits; " + identity +
		". No local normalized image path is available; ask the user to attach it again if needed.]"
}

// ProjectOffloadedImages returns a copy of the messages with the images at the
// given occurrences replaced by their placeholder text.
//
// The occurrences are (message index, image index) pairs, oldest first, which is how
// DSH records them in image/offload: the log says which ones are gone, and the
// request applies it. Nothing is deleted, so the bytes stay recoverable.
func ProjectOffloadedImages(messages []Message, offloaded map[int]map[int]bool) []Message {
	if len(offloaded) == 0 {
		return messages
	}
	out := make([]Message, len(messages))
	copy(out, messages)
	for messageIndex, images := range offloaded {
		if messageIndex < 0 || messageIndex >= len(out) || len(images) == 0 {
			continue
		}
		message := out[messageIndex]
		kept := make([]Image, 0, len(message.Images))
		var notes []string
		for imageIndex, image := range message.Images {
			if images[imageIndex] {
				notes = append(notes, OffloadedImageText(image))
				continue
			}
			kept = append(kept, image)
		}
		if len(notes) == 0 {
			continue
		}
		text := strings.Join(append([]string{message.Content}, notes...), "\n\n")
		message.Content = strings.TrimSpace(text)
		message.Images = kept
		out[messageIndex] = message
	}
	return out
}
