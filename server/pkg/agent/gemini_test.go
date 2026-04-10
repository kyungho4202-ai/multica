package agent

import (
	"context"
	"os"
	"path/filepath"
	"strings"
	"testing"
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
