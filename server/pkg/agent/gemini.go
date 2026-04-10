package agent

import (
	"context"
	"errors"
	"fmt"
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
// Scope (v1 — text-only):
//
//   - Streaming text generation via client.Models.GenerateContentStream
//   - System prompt injection (opts.SystemPrompt or auto-loaded from
//     {Cwd}/GEMINI.md written by execenv.InjectRuntimeConfig)
//   - Token usage reporting from GenerateContentResponseUsageMetadata
//   - Timeout, cancellation, and status mapping consistent with peer backends
//
// Not supported in v1 (planned for follow-up PRs):
//
//   - Function calling / tool use (MessageToolUse, MessageToolResult)
//     → logs warning if opts.MaxTurns > 0, executes as text-only.
//   - ResumeSessionID — Gemini has no CLI-style session files.
//     → logs warning, starts a new session.
//   - Multimodal inputs (images, file attachments).
//     → requires Backend interface extension; tracked separately.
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

	// Build request contents (user prompt) and config (system instruction).
	contents := genai.Text(prompt)

	config := &genai.GenerateContentConfig{}
	sysPrompt := resolveGeminiSystemPrompt(opts)
	if sysPrompt != "" {
		config.SystemInstruction = &genai.Content{
			Parts: []*genai.Part{{Text: sysPrompt}},
		}
	}

	b.cfg.Logger.Info("gemini started", "model", model, "cwd", opts.Cwd)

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
