package daemon

import (
	"context"
	"fmt"
	"io"
	"log/slog"
	"net/http"
	"os"
	"path/filepath"
	"strings"
	"time"

	"github.com/multica-ai/multica/server/pkg/agent"
)

// attachmentDownloadSubdir is the subdirectory (relative to env.WorkDir)
// where the daemon writes downloaded attachment bytes. Kept as a dotfile
// directory so agent CLIs don't accidentally treat these as source files.
const attachmentDownloadSubdir = ".multica_attachments"

// attachmentDownloadTimeout bounds a single HTTP GET for an attachment.
// S3 presigned URLs are typically fast, but we guard against hung
// connections that would otherwise block the task indefinitely.
const attachmentDownloadTimeout = 2 * time.Minute

// attachmentDownloader fetches attachment bytes from presigned URLs. It's
// a struct rather than bare functions so tests can inject a fake HTTP
// client, and so the download directory can be overridden for testing
// without touching env.WorkDir.
type attachmentDownloader struct {
	httpClient *http.Client
	logger     *slog.Logger
}

// newAttachmentDownloader returns a downloader that uses a dedicated HTTP
// client (separate from d.client's API client) because:
//
//  1. Presigned URLs point to S3/R2/etc., not the Multica API — auth
//     headers from the daemon token would be wasted or rejected.
//  2. A longer per-request timeout than the Multica API default is
//     appropriate for multi-MB attachments.
func newAttachmentDownloader(logger *slog.Logger) *attachmentDownloader {
	return &attachmentDownloader{
		httpClient: &http.Client{Timeout: attachmentDownloadTimeout},
		logger:     logger,
	}
}

// ResolveAttachments downloads every task attachment into
// {workDir}/.multica_attachments/ and returns a slice of agent.AttachmentRef
// values ready to pass into ExecOptions.Attachments.
//
// On any download error, previously-written files are left in place (not
// cleaned up) — the task workdir is already scoped to one task, and the
// caller treats a partial download as a hard failure. We return the error
// immediately rather than best-effort continuing because a missing image
// almost always means the model will produce wrong output.
func (a *attachmentDownloader) ResolveAttachments(ctx context.Context, workDir string, atts []TaskAttachmentData) ([]agent.AttachmentRef, error) {
	if len(atts) == 0 {
		return nil, nil
	}

	destDir := filepath.Join(workDir, attachmentDownloadSubdir)
	if err := os.MkdirAll(destDir, 0o755); err != nil {
		return nil, fmt.Errorf("create attachment dir %q: %w", destDir, err)
	}

	refs := make([]agent.AttachmentRef, 0, len(atts))
	for _, att := range atts {
		if att.DownloadURL == "" {
			return nil, fmt.Errorf("attachment %q (%s): missing download URL", att.Filename, att.ID)
		}

		// Sanitize filename to prevent path traversal via a malicious
		// attachment name sent from the server. filepath.Base drops any
		// directory components, and we strip path separators that might
		// have survived on different OSes.
		safeName := filepath.Base(att.Filename)
		safeName = strings.ReplaceAll(safeName, "/", "_")
		safeName = strings.ReplaceAll(safeName, "\\", "_")
		if safeName == "" || safeName == "." || safeName == ".." {
			safeName = att.ID // fall back to attachment ID
		}
		// Prefix with ID to avoid collisions if two attachments share the
		// same filename (e.g. two screenshots both named "image.png").
		localName := att.ID + "_" + safeName
		localPath := filepath.Join(destDir, localName)

		if err := a.downloadOne(ctx, att.DownloadURL, localPath); err != nil {
			return nil, fmt.Errorf("download attachment %q (%s): %w", att.Filename, att.ID, err)
		}

		refs = append(refs, agent.AttachmentRef{
			Path:     localPath,
			MIMEType: att.ContentType,
			Filename: safeName,
		})
	}

	a.logger.Info("attachments resolved", "count", len(refs), "dir", destDir)
	return refs, nil
}

// downloadOne fetches a single presigned URL to destPath. Writes are
// flushed and fsync'd-via-close before returning so the agent backend
// sees a complete file when it opens the path.
func (a *attachmentDownloader) downloadOne(ctx context.Context, url, destPath string) error {
	req, err := http.NewRequestWithContext(ctx, http.MethodGet, url, nil)
	if err != nil {
		return fmt.Errorf("build request: %w", err)
	}

	resp, err := a.httpClient.Do(req)
	if err != nil {
		return fmt.Errorf("http get: %w", err)
	}
	defer resp.Body.Close()

	if resp.StatusCode < 200 || resp.StatusCode >= 300 {
		// Drain body for the error message — limit to a few hundred bytes
		// since presigned URL errors are typically short XML/JSON blobs.
		body, _ := io.ReadAll(io.LimitReader(resp.Body, 512))
		return fmt.Errorf("http %d: %s", resp.StatusCode, strings.TrimSpace(string(body)))
	}

	// Write to a .tmp file first, then rename, so a crash mid-download
	// doesn't leave a partial file at the final path (which the backend
	// would happily read as truncated garbage).
	tmpPath := destPath + ".tmp"
	f, err := os.Create(tmpPath)
	if err != nil {
		return fmt.Errorf("create temp file: %w", err)
	}
	if _, err := io.Copy(f, resp.Body); err != nil {
		f.Close()
		os.Remove(tmpPath)
		return fmt.Errorf("copy body: %w", err)
	}
	if err := f.Close(); err != nil {
		os.Remove(tmpPath)
		return fmt.Errorf("close temp file: %w", err)
	}
	if err := os.Rename(tmpPath, destPath); err != nil {
		os.Remove(tmpPath)
		return fmt.Errorf("rename temp file: %w", err)
	}
	return nil
}
