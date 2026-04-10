package agent

import (
	"context"
	"errors"
	"fmt"
	"net/http"
	"os"
	"path/filepath"
	"strings"
	"time"

	"google.golang.org/genai"
)

// defaultGeminiModel is used when ExecOptions.Model and MULTICA_GEMINI_MODEL
// are both empty. gemini-2.0-flash is chosen for its balance of speed, cost,
// and quality — appropriate for most agent tasks.
const defaultGeminiModel = "gemini-2.0-flash"

// geminiBackend implements Backend using the official Google genai Go SDK
// (google.golang.org/genai). Unlike the CLI-based backends (claude, codex,
// opencode, openclaw), it does NOT spawn an external subprocess — the Gemini
// API is called directly from Go.
//
// Scope (v2 — text + multimodal input):
//
//   - Streaming text generation via client.Models.GenerateContentStream
//   - System prompt injection (opts.SystemPrompt or auto-loaded from
//     {Cwd}/GEMINI.md written by execenv.InjectRuntimeConfig)
//   - Multimodal input attachments (images, PDFs, audio, video) via
//     ExecOptions.Attachments. Each file is read from disk, MIME-detected
//     if not specified, and sent inline as a genai.Blob alongside the text
//     prompt in a single user Content.
//   - Token usage reporting from GenerateContentResponseUsageMetadata
//   - Timeout, cancellation, and status mapping consistent with peer backends
//
// Not supported in v2 (planned for follow-up PRs):
//
//   - Function calling / tool use (MessageToolUse, MessageToolResult)
//     → logs warning if opts.MaxTurns > 0, executes as text-only.
//   - ResumeSessionID — Gemini has no CLI-style session files.
//     → logs warning, starts a new session.
//   - Image / audio / video generation — v2 is input-only.
//
// Authentication: reads GEMINI_API_KEY first, then GOOGLE_API_KEY. At least
// one must be set at Execute time or an error is returned immediately.
type geminiBackend struct {
	cfg Config
}

func (b *geminiBackend) Execute(ctx context.Context, prompt string, opts ExecOptions) (*Session, error) {
	// Resolve API key. Prefer GEMINI_API_KEY (SDK's preferred name) over
	// GOOGLE_API_KEY (legacy / shared with other Google SDKs).
	apiKey := strings.TrimSpace(os.Getenv("GEMINI_API_KEY"))
	if apiKey == "" {
		apiKey = strings.TrimSpace(os.Getenv("GOOGLE_API_KEY"))
	}
	if apiKey == "" {
		return nil, errors.New("gemini: GEMINI_API_KEY or GOOGLE_API_KEY environment variable required")
	}

	// Resolve model.
	model := opts.Model
	if model == "" {
		model = defaultGeminiModel
	}

	// Resolve timeout. Matches the 20-minute default used by peer backends.
	timeout := opts.Timeout
	if timeout == 0 {
		timeout = 20 * time.Minute
	}
	runCtx, cancel := context.WithTimeout(ctx, timeout)

	// Warn on unsupported options rather than silently ignoring. Matches the
	// pattern used by opencodeBackend for --max-turns.
	if opts.MaxTurns > 0 {
		b.cfg.Logger.Warn("gemini does not support max-turns (v1 is text-only); ignoring", "maxTurns", opts.MaxTurns)
	}
	if opts.ResumeSessionID != "" {
		b.cfg.Logger.Warn("gemini does not support session resume; starting new session", "resumeSessionID", opts.ResumeSessionID)
	}

	// Create the client. NewClient validates the API key format and may
	// perform network setup — we do it before spawning the goroutine so
	// configuration errors are surfaced synchronously from Execute.
	client, err := genai.NewClient(runCtx, &genai.ClientConfig{
		APIKey:  apiKey,
		Backend: genai.BackendGeminiAPI,
	})
	if err != nil {
		cancel()
		return nil, fmt.Errorf("gemini: create client: %w", err)
	}

	// Build request contents (user prompt + any multimodal attachments) and
	// config (system instruction). buildGeminiContents fails fast on I/O
	// errors so the caller gets a clear error back from Execute rather than
	// an asynchronous failure on the result channel.
	contents, err := buildGeminiContents(prompt, opts.Attachments)
	if err != nil {
		cancel()
		return nil, fmt.Errorf("gemini: build contents: %w", err)
	}

	config := &genai.GenerateContentConfig{}
	sysPrompt := resolveGeminiSystemPrompt(opts)
	if sysPrompt != "" {
		config.SystemInstruction = &genai.Content{
			Parts: []*genai.Part{{Text: sysPrompt}},
		}
	}

	b.cfg.Logger.Info("gemini started", "model", model, "cwd", opts.Cwd, "attachments", len(opts.Attachments))

	msgCh := make(chan Message, 256)
	resCh := make(chan Result, 1)

	go func() {
		defer cancel()
		defer close(msgCh)
		defer close(resCh)

		startTime := time.Now()
		var output strings.Builder
		var usage TokenUsage
		finalStatus := "completed"
		var finalError string

		trySend(msgCh, Message{Type: MessageStatus, Status: "running"})

		for resp, streamErr := range client.Models.GenerateContentStream(runCtx, model, contents, config) {
			if streamErr != nil {
				// Distinguish timeout/cancel from real stream errors — the
				// runCtx.Err() check after the loop handles those authoritatively.
				if runCtx.Err() != nil {
					break
				}
				finalStatus = "failed"
				finalError = streamErr.Error()
				b.cfg.Logger.Warn("gemini stream error", "error", streamErr)
				trySend(msgCh, Message{Type: MessageError, Content: finalError})
				break
			}
			if resp == nil {
				continue
			}

			// Emit any text from this chunk.
			if text := resp.Text(); text != "" {
				output.WriteString(text)
				trySend(msgCh, Message{Type: MessageText, Content: text})
			}

			// Accumulate usage. Gemini reports the cumulative totals on every
			// chunk (not deltas), so we overwrite rather than add.
			if u := resp.UsageMetadata; u != nil {
				usage.InputTokens = int64(u.PromptTokenCount)
				usage.OutputTokens = int64(u.CandidatesTokenCount)
				usage.CacheReadTokens = int64(u.CachedContentTokenCount)
			}
		}

		duration := time.Since(startTime)

		// Map context errors to status codes last so they override stream errors
		// that were actually caused by timeout/cancel.
		switch runCtx.Err() {
		case context.DeadlineExceeded:
			finalStatus = "timeout"
			finalError = fmt.Sprintf("gemini timed out after %s", timeout)
		case context.Canceled:
			if finalStatus == "completed" {
				finalStatus = "aborted"
				finalError = "execution cancelled"
			}
		}

		b.cfg.Logger.Info("gemini finished", "status", finalStatus, "duration", duration.Round(time.Millisecond).String())

		var usageMap map[string]TokenUsage
		if usage.InputTokens > 0 || usage.OutputTokens > 0 || usage.CacheReadTokens > 0 {
			usageMap = map[string]TokenUsage{model: usage}
		}

		resCh <- Result{
			Status:     finalStatus,
			Output:     output.String(),
			Error:      finalError,
			DurationMs: duration.Milliseconds(),
			SessionID:  "", // Gemini SDK has no CLI-style session ID concept.
			Usage:      usageMap,
		}
	}()

	return &Session{Messages: msgCh, Result: resCh}, nil
}

// buildGeminiContents assembles the []*genai.Content slice sent to
// GenerateContentStream. A single user Content is produced, containing the
// text prompt followed by one inline-data Part per attachment — this mirrors
// the shape used in the genai example_test.go files.
//
// Attachment bytes are read eagerly (not streamed) because the genai SDK
// takes *Blob values and the inline representation expects the full byte
// slice up front. For very large files this could be expensive, but
// multimodal inputs in practice are images (<10 MB) or short audio clips.
// If the file doesn't exist we return an error from Execute immediately
// rather than failing asynchronously on the result channel.
//
// When att.MIMEType is empty we sniff the first 512 bytes using
// net/http.DetectContentType — the same algorithm used by the Go standard
// library for Content-Type headers. If the sniff falls back to
// "application/octet-stream" the call still succeeds; Gemini will reject
// the request with a clear error which surfaces via the stream error path.
func buildGeminiContents(prompt string, attachments []AttachmentRef) ([]*genai.Content, error) {
	if len(attachments) == 0 {
		return genai.Text(prompt), nil
	}

	parts := make([]*genai.Part, 0, len(attachments)+1)
	if prompt != "" {
		parts = append(parts, &genai.Part{Text: prompt})
	}

	for _, att := range attachments {
		if att.Path == "" {
			return nil, errors.New("attachment: Path is empty")
		}
		data, err := os.ReadFile(att.Path)
		if err != nil {
			return nil, fmt.Errorf("attachment %q: %w", att.Path, err)
		}
		mimeType := att.MIMEType
		if mimeType == "" {
			mimeType = detectAttachmentMIME(data, att.Path)
		}
		parts = append(parts, genai.NewPartFromBytes(data, mimeType))
	}

	// If the caller passed attachments but no prompt, we still need at least
	// one text part so Gemini has something to respond to.
	if prompt == "" {
		parts = append([]*genai.Part{{Text: "Describe the attached files."}}, parts...)
	}

	return []*genai.Content{{
		Role:  "user",
		Parts: parts,
	}}, nil
}

// detectAttachmentMIME picks a MIME type when the caller didn't specify one.
// It prefers net/http.DetectContentType (which sniffs the first 512 bytes and
// handles the common image/audio/video/pdf signatures) and only falls back to
// the file extension when the sniff is inconclusive. We never return "" so
// the genai SDK always has a content type to serialize.
func detectAttachmentMIME(data []byte, path string) string {
	if sniff := http.DetectContentType(data); sniff != "" && sniff != "application/octet-stream" {
		return sniff
	}
	// Extension fallback for formats whose binary signature isn't recognized
	// by net/http (rare for multimodal use, but keeps the behavior predictable).
	switch strings.ToLower(filepath.Ext(path)) {
	case ".md":
		return "text/markdown"
	case ".csv":
		return "text/csv"
	case ".json":
		return "application/json"
	}
	return "application/octet-stream"
}

// resolveGeminiSystemPrompt returns the system prompt to inject into the
// Gemini request, honoring (in order):
//
//  1. opts.SystemPrompt — explicit caller-provided prompt wins.
//  2. {opts.Cwd}/GEMINI.md — the meta skill file written by
//     execenv.InjectRuntimeConfig for the "gemini" provider. Mirrors how
//     Claude picks up CLAUDE.md and Codex picks up AGENTS.md natively.
//
// Returns "" if neither source produces content.
func resolveGeminiSystemPrompt(opts ExecOptions) string {
	if opts.SystemPrompt != "" {
		return opts.SystemPrompt
	}
	if opts.Cwd == "" {
		return ""
	}
	data, err := os.ReadFile(filepath.Join(opts.Cwd, "GEMINI.md"))
	if err != nil || len(data) == 0 {
		return ""
	}
	return string(data)
}
