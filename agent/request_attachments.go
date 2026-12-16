package agent

import (
	"context"
	"crypto/sha256"
	"encoding/hex"
	"fmt"
	"io"
	"math"
	"os"
	"strconv"

	"github.com/xhd2015/deepseek-harness-go/llm"
	"github.com/xhd2015/deepseek-harness-go/session"
)

type requestAttachmentVersion struct {
	stamp string
	size  int64
}

const missingAttachment = "missing"

func (s *modelRequestContext) attachmentVersion(id string) requestAttachmentVersion {
	path, err := attachmentPath(s.runner.tools.dshHome, id)
	if err != nil {
		return requestAttachmentVersion{}
	}
	f, err := os.Open(path)
	if os.IsNotExist(err) {
		return requestAttachmentVersion{stamp: missingAttachment}
	}
	if err != nil {
		return requestAttachmentVersion{}
	}
	defer f.Close()
	info, err := f.Stat()
	if err != nil || !info.Mode().IsRegular() {
		return requestAttachmentVersion{}
	}
	size := info.Size()
	if stamp := attachmentFileStamp(info); stamp != "" {
		return requestAttachmentVersion{
			stamp: "file:" + stamp + ":" + strconv.FormatInt(info.ModTime().UnixNano(), 10) + ":" + strconv.FormatInt(size, 10),
			size:  size,
		}
	}
	// The request cannot use a message larger than the existing read budget.
	// Bound this fallback even if the file grows while being inspected.
	hash := sha256.New()
	n, err := io.Copy(hash, io.LimitReader(f, llm.RequestBufferLimit+1))
	if err != nil || n > llm.RequestBufferLimit || n != size {
		return requestAttachmentVersion{}
	}
	return requestAttachmentVersion{stamp: "sha256:" + hex.EncodeToString(hash.Sum(nil)), size: size}
}

type attachmentCheckpointRange struct {
	firstOrder int64
	key        string
}

type requestAttachmentPlan struct {
	ranges   []attachmentCheckpointRange
	versions map[string]requestAttachmentVersion
	stop     int64
}

func (s *modelRequestContext) planRequestAttachments(ctx context.Context) (requestAttachmentPlan, error) {
	plan := requestAttachmentPlan{stop: math.MaxInt64}
	var key string
	var used int
	err := s.snapshot.WalkAttachments(ctx, func(order int64, id string) error {
		if plan.stop != math.MaxInt64 {
			return nil
		}
		used += len(id) + 256
		if used > llm.RequestBufferLimit {
			plan.stop = order
			return nil
		}
		version := s.attachmentVersion(id)
		if version.stamp == "" {
			plan.stop = order
			return nil
		}
		if plan.versions == nil {
			plan.versions = make(map[string]requestAttachmentVersion)
		}
		plan.versions[id] = version
		key = chainPrefixDigest(key, [2]string{id, version.stamp})
		entry := attachmentCheckpointRange{firstOrder: order, key: ":" + key}
		if n := len(plan.ranges); n > 0 && plan.ranges[n-1].firstOrder == order {
			plan.ranges[n-1] = entry
		} else {
			plan.ranges = append(plan.ranges, entry)
		}
		return nil
	})
	return plan, err
}

func (p requestAttachmentPlan) checkpoint(ctx context.Context, snapshot *session.ModelContextSnapshot, seed string, openToolOrder int64) (session.ModelRequestCheckpoint, error) {
	before := p.stop
	for i := len(p.ranges) - 1; i >= 0; i-- {
		entry := p.ranges[i]
		checkpoint, err := snapshot.RequestCheckpointBefore(ctx, seed+entry.key, openToolOrder, before)
		if err != nil {
			return checkpoint, err
		}
		if checkpoint.Order >= entry.firstOrder {
			checkpoint.AttachmentKey = entry.key
			return checkpoint, nil
		}
		before = entry.firstOrder
	}
	return snapshot.RequestCheckpointBefore(ctx, seed, openToolOrder, before)
}

func (s *modelRequestContext) validateRequestAttachments(ctx context.Context) error {
	for id, expected := range s.attachmentVersions {
		if err := ctx.Err(); err != nil {
			return err
		}
		if current := s.attachmentVersion(id); current != expected {
			return fmt.Errorf("model request: attachment %s changed while preparing the request", id)
		}
	}
	return nil
}

func (s *modelRequestContext) requestAttachmentReader() (func(string) ([]byte, error), *error, *bool) {
	var changed error
	var untracked bool
	load := func(id string) ([]byte, error) {
		data, err := s.runner.tools.loadAttachment(id)
		if version, ok := s.attachmentVersions[id]; !ok {
			untracked = true
		} else if version.stamp == missingAttachment {
			if !os.IsNotExist(err) {
				changed = fmt.Errorf("model request: attachment %s became available while preparing the request", id)
			}
		} else if err != nil || int64(len(data)) != version.size {
			changed = fmt.Errorf("model request: attachment %s could not be read at the measured version", id)
		}
		return data, err
	}
	return load, &changed, &untracked
}
