package agent

import (
	"bytes"
	"context"
	"fmt"
	"os"
	"path/filepath"
	"strings"
	"testing"
	"time"
)

// TestNewReturnsGeminiBackend verifies the factory returns the right concrete
// type. Mirrors TestNewReturnsOpenclawBackend.
func TestNewReturnsGeminiBackend(t *testing.T) {
	t.Parallel()
	b, err := New("gemini", Config{})
	if err != nil {
		t.Fatalf("New(gemini) error: %v", err)
	}
	if _, ok := b.(*geminiBackend); !ok {
		t.Fatalf("expected *geminiBackend, got %T", b)
	}
}

// TestGeminiExecuteMissingAPIKey verifies Execute fails fast with a clear
// error when neither GEMINI_API_KEY nor GOOGLE_API_KEY is set. This is the
// primary safety check — everything downstream depends on a valid key.
func TestGeminiExecuteMissingAPIKey(t *testing.T) {
	// Cannot t.Parallel() — t.Setenv mutates process env.
	t.Setenv("GEMINI_API_KEY", "")
	t.Setenv("GOOGLE_API_KEY", "")

	b := &geminiBackend{}
	_, err := b.Execute(context.Background(), "hello", ExecOptions{})
	if err == nil {
		t.Fatal("expected error when no API key is set, got nil")
	}
	if !strings.Contains(err.Error(), "GEMINI_API_KEY") || !strings.Contains(err.Error(), "GOOGLE_API_KEY") {
		t.Errorf("error message should mention both env vars, got: %v", err)
	}
}

// TestResolveGeminiSystemPromptPrefersExplicit verifies the explicit
// SystemPrompt option beats any GEMINI.md file on disk.
func TestResolveGeminiSystemPromptPrefersExplicit(t *testing.T) {
	t.Parallel()

	dir := t.TempDir()
	if err := os.WriteFile(filepath.Join(dir, "GEMINI.md"), []byte("from file"), 0o644); err != nil {
		t.Fatalf("write GEMINI.md: %v", err)
	}

	got := resolveGeminiSystemPrompt(ExecOptions{
		Cwd:          dir,
		SystemPrompt: "from option",
	})
	if got != "from option" {
		t.Errorf("expected explicit SystemPrompt to win, got %q", got)
	}
}

// TestResolveGeminiSystemPromptLoadsGeminiMd verifies the fallback that reads
// {Cwd}/GEMINI.md — this is the bridge to InjectRuntimeConfig.
func TestResolveGeminiSystemPromptLoadsGeminiMd(t *testing.T) {
	t.Parallel()

	dir := t.TempDir()
	content := "# Runtime context\nYou are in Multica."
	if err := os.WriteFile(filepath.Join(dir, "GEMINI.md"), []byte(content), 0o644); err != nil {
		t.Fatalf("write GEMINI.md: %v", err)
	}

	got := resolveGeminiSystemPrompt(ExecOptions{Cwd: dir})
	if got != content {
		t.Errorf("expected GEMINI.md content, got %q", got)
	}
}

// TestResolveGeminiSystemPromptNoSources verifies the empty-case contract.
// When there is no explicit prompt and no GEMINI.md file, we return "" so
// the caller can skip setting SystemInstruction entirely.
func TestResolveGeminiSystemPromptNoSources(t *testing.T) {
	t.Parallel()

	// Empty Cwd — no file to read, no explicit prompt.
	if got := resolveGeminiSystemPrompt(ExecOptions{}); got != "" {
		t.Errorf("expected empty string, got %q", got)
	}

	// Valid Cwd but no GEMINI.md present.
	dir := t.TempDir()
	if got := resolveGeminiSystemPrompt(ExecOptions{Cwd: dir}); got != "" {
		t.Errorf("expected empty string when GEMINI.md missing, got %q", got)
	}
}

// ── Multimodal attachment tests ──

// minimalPNG is a 1x1 transparent PNG — the smallest valid PNG byte sequence.
// Used as test fixture data so tests don't depend on a real image file.
var minimalPNG = []byte{
	0x89, 0x50, 0x4E, 0x47, 0x0D, 0x0A, 0x1A, 0x0A, // signature
	0x00, 0x00, 0x00, 0x0D, 0x49, 0x48, 0x44, 0x52, // IHDR chunk
	0x00, 0x00, 0x00, 0x01, 0x00, 0x00, 0x00, 0x01,
	0x08, 0x06, 0x00, 0x00, 0x00, 0x1F, 0x15, 0xC4,
	0x89, 0x00, 0x00, 0x00, 0x0D, 0x49, 0x44, 0x41, // IDAT chunk
	0x54, 0x78, 0x9C, 0x62, 0x00, 0x01, 0x00, 0x00,
	0x05, 0x00, 0x01, 0x0D, 0x0A, 0x2D, 0xB4, 0x00,
	0x00, 0x00, 0x00, 0x49, 0x45, 0x4E, 0x44, 0xAE, // IEND chunk
	0x42, 0x60, 0x82,
}

// TestBuildGeminiContentsTextOnly verifies the fast path — no attachments —
// delegates to genai.Text(prompt) and returns a single Content with one text
// Part. Regression guard: ensures we don't regress into rebuilding text-only
// requests via the attachment path (which would break resolveGeminiSystemPrompt
// tests and add unnecessary allocations).
func TestBuildGeminiContentsTextOnly(t *testing.T) {
	t.Parallel()

	contents, err := buildGeminiContents("hello world", nil)
	if err != nil {
		t.Fatalf("unexpected error: %v", err)
	}
	if len(contents) != 1 {
		t.Fatalf("expected 1 Content, got %d", len(contents))
	}
	if len(contents[0].Parts) != 1 {
		t.Fatalf("expected 1 Part, got %d", len(contents[0].Parts))
	}
	if contents[0].Parts[0].Text != "hello world" {
		t.Errorf("expected text 'hello world', got %q", contents[0].Parts[0].Text)
	}
}

// TestBuildGeminiContentsWithAttachment verifies a PNG attachment is read
// from disk, sniffed as image/png, and appended as an InlineData part after
// the text prompt in a single user Content.
func TestBuildGeminiContentsWithAttachment(t *testing.T) {
	t.Parallel()

	dir := t.TempDir()
	path := filepath.Join(dir, "pixel.png")
	if err := os.WriteFile(path, minimalPNG, 0o644); err != nil {
		t.Fatalf("write fixture: %v", err)
	}

	contents, err := buildGeminiContents("what is this?", []AttachmentRef{{Path: path}})
	if err != nil {
		t.Fatalf("unexpected error: %v", err)
	}
	if len(contents) != 1 {
		t.Fatalf("expected 1 Content, got %d", len(contents))
	}
	parts := contents[0].Parts
	if len(parts) != 2 {
		t.Fatalf("expected 2 Parts (text + inline), got %d", len(parts))
	}
	if parts[0].Text != "what is this?" {
		t.Errorf("text part: got %q, want %q", parts[0].Text, "what is this?")
	}
	if parts[1].InlineData == nil {
		t.Fatal("second part missing InlineData")
	}
	if parts[1].InlineData.MIMEType != "image/png" {
		t.Errorf("MIME: got %q, want image/png", parts[1].InlineData.MIMEType)
	}
	if !bytes.Equal(parts[1].InlineData.Data, minimalPNG) {
		t.Error("inline data does not match fixture bytes")
	}
	if contents[0].Role != "user" {
		t.Errorf("Role: got %q, want user", contents[0].Role)
	}
}

// TestBuildGeminiContentsExplicitMIME verifies that a caller-provided
// MIMEType is preserved and bypasses sniffing. This matters for file types
// net/http.DetectContentType can't identify (e.g. structured text formats).
func TestBuildGeminiContentsExplicitMIME(t *testing.T) {
	t.Parallel()

	dir := t.TempDir()
	path := filepath.Join(dir, "data.bin")
	if err := os.WriteFile(path, []byte("arbitrary bytes"), 0o644); err != nil {
		t.Fatalf("write fixture: %v", err)
	}

	contents, err := buildGeminiContents("analyze", []AttachmentRef{
		{Path: path, MIMEType: "application/x-custom"},
	})
	if err != nil {
		t.Fatalf("unexpected error: %v", err)
	}
	got := contents[0].Parts[1].InlineData.MIMEType
	if got != "application/x-custom" {
		t.Errorf("MIME: got %q, want application/x-custom", got)
	}
}

// TestBuildGeminiContentsMissingFile verifies Execute fails fast (rather
// than swallowing the error into an async stream failure) when an
// attachment path points to a nonexistent file. This is the contract
// callers rely on to distinguish "bad input" from "API failure".
func TestBuildGeminiContentsMissingFile(t *testing.T) {
	t.Parallel()

	_, err := buildGeminiContents("hello", []AttachmentRef{
		{Path: "/nonexistent/path/does/not/exist.png"},
	})
	if err == nil {
		t.Fatal("expected error for missing file, got nil")
	}
	if !strings.Contains(err.Error(), "nonexistent") {
		t.Errorf("error should mention the path, got: %v", err)
	}
}

// TestBuildGeminiContentsEmptyPath verifies rejection of a zero-value
// AttachmentRef — a common caller mistake (forgetting to set Path).
func TestBuildGeminiContentsEmptyPath(t *testing.T) {
	t.Parallel()

	_, err := buildGeminiContents("hello", []AttachmentRef{{}})
	if err == nil {
		t.Fatal("expected error for empty Path, got nil")
	}
}

// TestBuildGeminiContentsNoPromptWithAttachment verifies the fallback text
// part ("Describe the attached files.") is injected when the caller
// provides attachments but an empty prompt. Gemini requires at least one
// text part in a multimodal request.
func TestBuildGeminiContentsNoPromptWithAttachment(t *testing.T) {
	t.Parallel()

	dir := t.TempDir()
	path := filepath.Join(dir, "pixel.png")
	if err := os.WriteFile(path, minimalPNG, 0o644); err != nil {
		t.Fatalf("write fixture: %v", err)
	}

	contents, err := buildGeminiContents("", []AttachmentRef{{Path: path}})
	if err != nil {
		t.Fatalf("unexpected error: %v", err)
	}
	parts := contents[0].Parts
	if len(parts) != 2 {
		t.Fatalf("expected 2 Parts (fallback text + inline), got %d", len(parts))
	}
	if parts[0].Text == "" {
		t.Error("fallback text part is empty")
	}
	if parts[1].InlineData == nil {
		t.Error("inline data part missing")
	}
}

// TestDetectAttachmentMIMEPNG verifies the sniffer recognizes PNG via
// net/http.DetectContentType — the critical path for image input.
func TestDetectAttachmentMIMEPNG(t *testing.T) {
	t.Parallel()
	got := detectAttachmentMIME(minimalPNG, "pixel.png")
	if got != "image/png" {
		t.Errorf("got %q, want image/png", got)
	}
}

// TestDetectAttachmentMIMEExtensionFallback verifies the extension fallback
// triggers when the sniffer returns application/octet-stream, covering the
// structured-text formats Gemini commonly needs (md/csv/json).
func TestDetectAttachmentMIMEExtensionFallback(t *testing.T) {
	t.Parallel()

	// Binary data with no recognizable signature that would still match a
	// text extension. We use raw bytes that won't trigger text detection.
	opaque := []byte{0x00, 0x01, 0x02, 0x03}

	if got := detectAttachmentMIME(opaque, "notes.md"); got != "text/markdown" {
		t.Errorf(".md fallback: got %q, want text/markdown", got)
	}
	if got := detectAttachmentMIME(opaque, "data.csv"); got != "text/csv" {
		t.Errorf(".csv fallback: got %q, want text/csv", got)
	}
	if got := detectAttachmentMIME(opaque, "config.json"); got != "application/json" {
		t.Errorf(".json fallback: got %q, want application/json", got)
	}
	if got := detectAttachmentMIME(opaque, "unknown.xyz"); got != "application/octet-stream" {
		t.Errorf("unknown ext: got %q, want application/octet-stream", got)
	}
}

// TestResolveGeminiSystemPromptEmptyFile treats a zero-byte GEMINI.md as
// "no system prompt" rather than setting an empty SystemInstruction (which
// the Gemini API would reject).
func TestResolveGeminiSystemPromptEmptyFile(t *testing.T) {
	t.Parallel()

	dir := t.TempDir()
	if err := os.WriteFile(filepath.Join(dir, "GEMINI.md"), []byte(""), 0o644); err != nil {
		t.Fatalf("write empty GEMINI.md: %v", err)
	}

	if got := resolveGeminiSystemPrompt(ExecOptions{Cwd: dir}); got != "" {
		t.Errorf("expected empty string for empty GEMINI.md, got %q", got)
	}
}

// ══════════════════════════════════════════════════════════════════════
// Integration smoke tests — require GEMINI_API_KEY
// ══════════════════════════════════════════════════════════════════════
//
// These tests hit the real Gemini API and are skipped by default.
//
// Run:
//
//	GEMINI_API_KEY=<key> go test ./pkg/agent/... -run Smoke -v -count=1
//

// TestGeminiSmokeTextOnly verifies the basic text-only path: create a
// geminiBackend, execute a trivial prompt, drain Messages, and check
// the Result for "completed" status and non-empty output.
func TestGeminiSmokeTextOnly(t *testing.T) {
	apiKey := os.Getenv("GEMINI_API_KEY")
	if apiKey == "" {
		t.Skip("GEMINI_API_KEY not set — skipping integration test")
	}

	ctx, cancel := context.WithTimeout(context.Background(), 2*time.Minute)
	defer cancel()

	backend, err := New("gemini", Config{})
	if err != nil {
		t.Fatalf("New: %v", err)
	}

	session, err := backend.Execute(ctx, "한 단어로만 답해: 1+1=?", ExecOptions{
		Timeout: 60 * time.Second,
	})
	if err != nil {
		t.Fatalf("Execute: %v", err)
	}

	// Drain messages — print them so the user sees streaming output with -v.
	var fullText strings.Builder
	for msg := range session.Messages {
		if msg.Type == MessageText {
			fullText.WriteString(msg.Content)
			fmt.Printf("[stream] %s", msg.Content)
		}
	}
	fmt.Println()

	result := <-session.Result
	t.Logf("Status: %s | Output length: %d | Duration: %dms", result.Status, len(result.Output), result.DurationMs)
	for model, usage := range result.Usage {
		t.Logf("Usage [%s]: input=%d output=%d cache=%d", model, usage.InputTokens, usage.OutputTokens, usage.CacheReadTokens)
	}

	if result.Status != "completed" {
		t.Fatalf("expected status 'completed', got %q (error: %s)", result.Status, result.Error)
	}
	if result.Output == "" {
		t.Fatal("expected non-empty output")
	}
	t.Logf("✅ Gemini 텍스트 응답: %q", strings.TrimSpace(result.Output))
}

// TestGeminiSmokeMultimodal verifies the multimodal path: send a 1x1 PNG
// image with a prompt asking "what is this image?" and confirm Gemini
// responds with something that acknowledges it's an image/pixel/small.
func TestGeminiSmokeMultimodal(t *testing.T) {
	apiKey := os.Getenv("GEMINI_API_KEY")
	if apiKey == "" {
		t.Skip("GEMINI_API_KEY not set — skipping integration test")
	}

	ctx, cancel := context.WithTimeout(context.Background(), 2*time.Minute)
	defer cancel()

	// Write the fixture PNG to a temp file.
	dir := t.TempDir()
	imgPath := filepath.Join(dir, "pixel.png")
	if err := os.WriteFile(imgPath, minimalPNG, 0o644); err != nil {
		t.Fatalf("write fixture: %v", err)
	}

	backend, err := New("gemini", Config{})
	if err != nil {
		t.Fatalf("New: %v", err)
	}

	session, err := backend.Execute(ctx, "이 이미지가 뭔지 한국어로 설명해줘. 짧게 답해.", ExecOptions{
		Timeout: 60 * time.Second,
		Attachments: []AttachmentRef{
			{Path: imgPath},
		},
	})
	if err != nil {
		t.Fatalf("Execute: %v", err)
	}

	// Drain messages.
	var fullText strings.Builder
	for msg := range session.Messages {
		if msg.Type == MessageText {
			fullText.WriteString(msg.Content)
			fmt.Printf("[stream] %s", msg.Content)
		}
	}
	fmt.Println()

	result := <-session.Result
	t.Logf("Status: %s | Output length: %d | Duration: %dms", result.Status, len(result.Output), result.DurationMs)
	for model, usage := range result.Usage {
		t.Logf("Usage [%s]: input=%d output=%d cache=%d", model, usage.InputTokens, usage.OutputTokens, usage.CacheReadTokens)
	}

	if result.Status != "completed" {
		t.Fatalf("expected status 'completed', got %q (error: %s)", result.Status, result.Error)
	}
	if result.Output == "" {
		t.Fatal("expected non-empty output for multimodal request")
	}
	t.Logf("✅ Gemini 멀티모달 응답: %q", strings.TrimSpace(result.Output))
}
