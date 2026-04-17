package openai

import (
	"bytes"
	"context"
	"errors"
	"fmt"
	"io"
	"mime/multipart"
	"net/http"
	"os"
	"os/exec"
	"path/filepath"
	"strconv"
	"strings"

	"github.com/gin-gonic/gin"
	"github.com/router-for-me/CLIProxyAPI/v6/internal/interfaces"
)

const localWhisperPythonScript = `
import json
import os
import sys
import tempfile

import whisper
from whisper.utils import get_writer

audio_path = sys.argv[1]
model_name = sys.argv[2]
language = sys.argv[3] or None
prompt = sys.argv[4] or None
response_format = sys.argv[5] or "json"
word_timestamps = sys.argv[6] == "1"
temperature = float(sys.argv[7]) if sys.argv[7] else 0.0

model = whisper.load_model(model_name)
result = model.transcribe(
    audio=audio_path,
    task="transcribe",
    language=language,
    initial_prompt=prompt,
    fp16=False,
    condition_on_previous_text=False,
    word_timestamps=word_timestamps,
    temperature=temperature,
)

def build_verbose(res):
    segments = []
    words = []
    duration = 0.0
    for idx, seg in enumerate(res.get("segments") or []):
        start = float(seg.get("start", 0.0) or 0.0)
        end = float(seg.get("end", 0.0) or 0.0)
        if end > duration:
            duration = end
        segments.append({
            "id": seg.get("id", idx),
            "start": start,
            "end": end,
            "text": (seg.get("text") or "").strip(),
        })
        for word in (seg.get("words") or []):
            words.append({
                "word": word.get("word", ""),
                "start": float(word.get("start", 0.0) or 0.0),
                "end": float(word.get("end", 0.0) or 0.0),
            })
    if not duration and segments:
        duration = float(segments[-1]["end"])
    out = {
        "task": "transcribe",
        "language": res.get("language"),
        "duration": duration,
        "text": (res.get("text") or "").strip(),
        "segments": segments,
    }
    if words:
        out["words"] = words
    return out

text = (result.get("text") or "").strip()

if response_format == "text":
    sys.stdout.write(text)
elif response_format == "json":
    sys.stdout.write(json.dumps({"text": text}, ensure_ascii=False))
elif response_format == "verbose_json":
    sys.stdout.write(json.dumps(build_verbose(result), ensure_ascii=False))
elif response_format in ("srt", "vtt", "tsv", "all"):
    with tempfile.TemporaryDirectory() as tmpdir:
        writer = get_writer(response_format, tmpdir)
        writer(result, audio_path)
        base = os.path.splitext(os.path.basename(audio_path))[0]
        out_path = os.path.join(tmpdir, base + "." + response_format)
        with open(out_path, "r", encoding="utf-8") as f:
            sys.stdout.write(f.read())
else:
    raise SystemExit("unsupported response_format: " + response_format)
`

type openAIAudioTranscriptionRequest struct {
	Model                 string
	Language              string
	Prompt                string
	ResponseFormat        string
	TimestampGranularites []string
	Temperature           string
	FileHeader            *multipart.FileHeader
}

type localAudioTranscriptionResponse struct {
	ContentType string
	Body        []byte
}

var runLocalAudioTranscription = executeLocalAudioTranscription

func (h *OpenAIAPIHandler) AudioTranscriptions(c *gin.Context) {
	req, errMsg := parseOpenAITranscriptionRequest(c)
	if errMsg != nil {
		h.WriteErrorResponse(c, errMsg)
		return
	}

	cliCtx, cliCancel := h.GetContextWithCancel(h, c, context.Background())
	stopKeepAlive := h.StartNonStreamingKeepAlive(c, cliCtx)
	resp, execErr := runLocalAudioTranscription(cliCtx, req)
	stopKeepAlive()
	if execErr != nil {
		h.WriteErrorResponse(c, execErr)
		cliCancel(execErr.Error)
		return
	}

	contentType := strings.TrimSpace(resp.ContentType)
	if contentType == "" {
		contentType = "application/json; charset=utf-8"
	}
	c.Header("Content-Type", contentType)
	c.Status(http.StatusOK)
	_, _ = c.Writer.Write(resp.Body)
	cliCancel()
}

func parseOpenAITranscriptionRequest(c *gin.Context) (*openAIAudioTranscriptionRequest, *interfaces.ErrorMessage) {
	if c == nil {
		return nil, invalidAudioTranscriptionRequest("request context is required")
	}

	fileHeader, err := c.FormFile("file")
	if err != nil {
		return nil, invalidAudioTranscriptionRequest("file is required")
	}

	model := strings.TrimSpace(c.PostForm("model"))
	if model == "" {
		return nil, invalidAudioTranscriptionRequest("model is required")
	}
	if _, err := resolveLocalTranscriptionModel(model); err != nil {
		return nil, invalidAudioTranscriptionRequest(err.Error())
	}

	responseFormat := strings.ToLower(strings.TrimSpace(c.DefaultPostForm("response_format", "json")))
	switch responseFormat {
	case "json", "text", "srt", "verbose_json", "vtt":
	default:
		return nil, invalidAudioTranscriptionRequest("unsupported response_format")
	}

	temperature := strings.TrimSpace(c.PostForm("temperature"))
	if temperature != "" {
		if _, err := strconv.ParseFloat(temperature, 64); err != nil {
			return nil, invalidAudioTranscriptionRequest("temperature must be a number")
		}
	}

	return &openAIAudioTranscriptionRequest{
		Model:                 model,
		Language:              strings.TrimSpace(c.PostForm("language")),
		Prompt:                strings.TrimSpace(c.PostForm("prompt")),
		ResponseFormat:        responseFormat,
		TimestampGranularites: parseTimestampGranularities(c),
		Temperature:           temperature,
		FileHeader:            fileHeader,
	}, nil
}

func parseTimestampGranularities(c *gin.Context) []string {
	if c == nil || c.Request == nil || c.Request.MultipartForm == nil {
		return nil
	}
	values := append([]string(nil), c.Request.MultipartForm.Value["timestamp_granularities"]...)
	values = append(values, c.Request.MultipartForm.Value["timestamp_granularities[]"]...)
	seen := make(map[string]struct{}, len(values))
	out := make([]string, 0, len(values))
	for _, value := range values {
		normalized := strings.ToLower(strings.TrimSpace(value))
		if normalized == "" {
			continue
		}
		if _, ok := seen[normalized]; ok {
			continue
		}
		seen[normalized] = struct{}{}
		out = append(out, normalized)
	}
	return out
}

func invalidAudioTranscriptionRequest(message string) *interfaces.ErrorMessage {
	return &interfaces.ErrorMessage{
		StatusCode: http.StatusBadRequest,
		Error:      errors.New(message),
	}
}

func executeLocalAudioTranscription(ctx context.Context, req *openAIAudioTranscriptionRequest) (*localAudioTranscriptionResponse, *interfaces.ErrorMessage) {
	if req == nil || req.FileHeader == nil {
		return nil, invalidAudioTranscriptionRequest("file is required")
	}

	backendModel, err := resolveLocalTranscriptionModel(req.Model)
	if err != nil {
		return nil, invalidAudioTranscriptionRequest(err.Error())
	}

	file, err := req.FileHeader.Open()
	if err != nil {
		return nil, &interfaces.ErrorMessage{StatusCode: http.StatusBadRequest, Error: fmt.Errorf("failed to read uploaded file: %w", err)}
	}
	defer file.Close()

	tmpDir, err := os.MkdirTemp("", "cliproxy-audio-*")
	if err != nil {
		return nil, &interfaces.ErrorMessage{StatusCode: http.StatusInternalServerError, Error: fmt.Errorf("failed to create temp directory: %w", err)}
	}
	defer os.RemoveAll(tmpDir)

	audioPath, err := saveUploadedAudio(tmpDir, req.FileHeader, file)
	if err != nil {
		return nil, &interfaces.ErrorMessage{StatusCode: http.StatusInternalServerError, Error: fmt.Errorf("failed to persist uploaded file: %w", err)}
	}

	wordTimestamps := wantsWordTimestamps(req.TimestampGranularites)
	body, contentType, err := runWhisperPython(ctx, audioPath, backendModel, req.Language, req.Prompt, req.ResponseFormat, wordTimestamps, req.Temperature)
	if err != nil {
		return nil, &interfaces.ErrorMessage{StatusCode: http.StatusInternalServerError, Error: err}
	}

	return &localAudioTranscriptionResponse{
		ContentType: contentType,
		Body:        body,
	}, nil
}

func saveUploadedAudio(tmpDir string, fileHeader *multipart.FileHeader, src multipart.File) (string, error) {
	ext := filepath.Ext(strings.TrimSpace(fileHeader.Filename))
	if ext == "" {
		ext = ".bin"
	}
	dstPath := filepath.Join(tmpDir, "input"+ext)
	dst, err := os.Create(dstPath)
	if err != nil {
		return "", err
	}
	defer dst.Close()
	if _, err := io.Copy(dst, src); err != nil {
		return "", err
	}
	return dstPath, nil
}

func wantsWordTimestamps(values []string) bool {
	for _, value := range values {
		if strings.EqualFold(strings.TrimSpace(value), "word") {
			return true
		}
	}
	return false
}

func resolveLocalTranscriptionModel(requested string) (string, error) {
	override := strings.TrimSpace(os.Getenv("CLIPROXY_AUDIO_TRANSCRIPTION_MODEL"))
	if override != "" {
		return override, nil
	}

	switch strings.ToLower(strings.TrimSpace(requested)) {
	case "whisper-1", "whisper-local", "gpt-4o-mini-transcribe", "":
		return "base", nil
	case "gpt-4o-transcribe":
		return "small", nil
	case "tiny", "base", "small", "medium", "large", "large-v2", "large-v3", "turbo":
		return strings.ToLower(strings.TrimSpace(requested)), nil
	default:
		return "", fmt.Errorf("unsupported transcription model %q", requested)
	}
}

func runWhisperPython(ctx context.Context, audioPath, modelName, language, prompt, responseFormat string, wordTimestamps bool, temperature string) ([]byte, string, error) {
	if strings.TrimSpace(temperature) == "" {
		temperature = "0"
	}
	wordFlag := "0"
	if wordTimestamps {
		wordFlag = "1"
	}

	cmd := exec.CommandContext(
		ctx,
		"python3",
		"-c",
		localWhisperPythonScript,
		audioPath,
		modelName,
		language,
		prompt,
		responseFormat,
		wordFlag,
		temperature,
	)
	var stdout bytes.Buffer
	var stderr bytes.Buffer
	cmd.Stdout = &stdout
	cmd.Stderr = &stderr
	if err := cmd.Run(); err != nil {
		msg := strings.TrimSpace(stderr.String())
		if msg == "" {
			msg = err.Error()
		}
		return nil, "", fmt.Errorf("local whisper transcription failed: %s", msg)
	}

	contentType := "application/json; charset=utf-8"
	switch responseFormat {
	case "text":
		contentType = "text/plain; charset=utf-8"
	case "srt", "vtt":
		contentType = "text/plain; charset=utf-8"
	}
	return stdout.Bytes(), contentType, nil
}
