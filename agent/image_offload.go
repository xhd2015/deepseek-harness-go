package agent

// Images that no longer fit a request.
//
// DSH has two layers and both matter (packages/compaction/compaction-image-offload):
// a request is measured against the route's image budget before it is sent, and a
// provider that answers IMAGE_OFFLOAD_REQUIRED gets its demand satisfied without
// spending retry budget. Only the second layer would never run in practice, because
// a correct budget stops the request from being too large in the first place.
//
// What is dropped is recorded, not just applied: `image/offload` names the message
// and image occurrences, so the decision survives a reload and a reader can see why
// an image the user sent is no longer in the request.

import (
	"context"
	"encoding/json"
	"strings"

	"github.com/xhd2015/deepseek-harness-go/llm"
	"github.com/xhd2015/deepseek-harness-go/session"
)

// imageOffloadTarget is one message whose images were partially replaced.
type imageOffloadTarget struct {
	Seq          int64 `json:"seq"`
	ImageIndexes []int `json:"imageIndexes"`
}

// offloadedImageIndexes reads the durable decisions into a per-seq index set.
func offloadedImageIndexes(sess *session.Session) map[int64]map[int]bool {
	if sess == nil {
		return nil
	}
	out := map[int64]map[int]bool{}
	for _, event := range sess.Events(session.EventImageOffload) {
		if event.Type != session.EventImageOffload {
			continue
		}
		var stored struct {
			Targets []imageOffloadTarget `json:"targets"`
		}
		if json.Unmarshal(event.Data, &stored) != nil {
			continue
		}
		for _, target := range stored.Targets {
			indexes := out[target.Seq]
			if indexes == nil {
				indexes = map[int]bool{}
				out[target.Seq] = indexes
			}
			for _, index := range target.ImageIndexes {
				indexes[index] = true
			}
		}
	}
	return out
}

// retainedImages lists every image still in the request, oldest first, with the
// message it belongs to.
func (r *Runner) retainedImages(sess *session.Session) ([]struct {
	Seq   int64
	Index int
	Image llm.Image
}, error) {
	offloaded := offloadedImageIndexes(sess)
	var out []struct {
		Seq   int64
		Index int
		Image llm.Image
	}
	used := 0
	err := sess.WalkModelContextEvents(context.Background(), session.SeqRange{}, func(event session.Event) error {
		images := r.imagesOfEvent(event)
		for index, image := range images {
			if offloaded[event.Seq][index] {
				continue
			}
			used += len(image.Data) + 96
			if used > sess.MaterializeLimit() {
				return session.ErrReadBudget
			}
			out = append(out, struct {
				Seq   int64
				Index int
				Image llm.Image
			}{Seq: event.Seq, Index: index, Image: image})
		}
		return nil
	}, session.EventUserMessage, session.EventToolResult)
	return out, err
}

// offloadOldestImages records that the oldest count retained images are replaced.
// It returns the number actually recorded.
func (r *Runner) offloadOldestImages(sess *session.Session, count int) (int, error) {
	if count <= 0 {
		return 0, nil
	}
	retained, err := r.retainedImages(sess)
	if err != nil {
		return 0, err
	}
	if len(retained) == 0 {
		return 0, nil
	}
	if count > len(retained) {
		count = len(retained)
	}
	bySeq := map[int64][]int{}
	var order []int64
	for _, image := range retained[:count] {
		if _, seen := bySeq[image.Seq]; !seen {
			order = append(order, image.Seq)
		}
		bySeq[image.Seq] = append(bySeq[image.Seq], image.Index)
	}
	targets := make([]imageOffloadTarget, 0, len(order))
	for _, seq := range order {
		targets = append(targets, imageOffloadTarget{Seq: seq, ImageIndexes: bySeq[seq]})
	}
	if _, err := sess.Append(session.EventImageOffload, map[string]any{"targets": targets}); err != nil {
		return 0, err
	}
	return count, nil
}

// enforceImageBudget applies the proactive layer: if the request would exceed the
// route's image budget, the oldest images are recorded as offloaded before it is
// built. It returns how many were dropped.
func (r *Runner) enforceImageBudget(sess *session.Session, budget llm.ImageBudget) (int, error) {
	retained, err := r.retainedImages(sess)
	if err != nil {
		return 0, err
	}
	if len(retained) == 0 {
		return 0, nil
	}
	lengths := make([]int64, 0, len(retained))
	for _, image := range retained {
		lengths = append(lengths, llm.InlineImageBytes(image.Image))
	}
	count := llm.RequiredImageOffload(lengths, budget)
	if count == 0 {
		return 0, nil
	}
	return r.offloadOldestImages(sess, count)
}

// offloadImagesForFailure answers a provider that demands it: the failure names how
// many of the oldest retained images must go.
func (r *Runner) offloadImagesForFailure(sess *session.Session, failure *llm.Failure) (int, error) {
	if failure == nil || failure.OffloadImages <= 0 {
		return 0, nil
	}
	return r.offloadOldestImages(sess, failure.OffloadImages)
}

// imagesOfEvent reads the images a surface row carries, using the same resolution
// the request uses. A second interpretation here is how the budget and the request
// ended up disagreeing about which images exist.
func (r *Runner) imagesOfEvent(event session.Event) []llm.Image {
	var stored struct {
		Content []transcriptBlock `json:"content"`
	}
	if json.Unmarshal(event.Data, &stored) != nil {
		return nil
	}
	return r.userImages(stored.Content)
}

// offloadedImagePlaceholder is llm's wording for one omitted image.
func offloadedImagePlaceholder(image llm.Image) string {
	return llm.OffloadedImageText(image)
}

// imageBudgetOf is the route's budget, or DSH's default when it declares none.
func imageBudgetOf(routeBudget llm.ImageBudget) llm.ImageBudget {
	return routeBudget.WithDefaults()
}

var _ = strings.TrimSpace

// splitOffloadedImages separates the images still in the request from the notes that
// replace the ones recorded as offloaded.
func splitOffloadedImages(images []llm.Image, offloaded map[int]bool) ([]llm.Image, []string) {
	if len(offloaded) == 0 {
		return images, nil
	}
	kept := make([]llm.Image, 0, len(images))
	var notes []string
	for index, image := range images {
		if offloaded[index] {
			notes = append(notes, offloadedImagePlaceholder(image))
			continue
		}
		kept = append(kept, image)
	}
	return kept, notes
}
