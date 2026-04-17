package openai

import (
	"bytes"
	"context"
	"encoding/json"
	"mime/multipart"
	"net/http"
	"net/http/httptest"
	"strings"
	"testing"

	"github.com/gin-gonic/gin"
	"github.com/router-for-me/CLIProxyAPI/v6/internal/interfaces"
	"github.com/router-for-me/CLIProxyAPI/v6/sdk/api/handlers"
	sdkconfig "github.com/router-for-me/CLIProxyAPI/v6/sdk/config"
	"github.com/tidwall/gjson"
)

func TestOpenAIAudioTranscriptionsParsesMultipartAndReturnsJSON(t *testing.T) {
	gin.SetMode(gin.TestMode)

	originalRunner := runLocalAudioTranscription
	defer func() { runLocalAudioTranscription = originalRunner }()

	var captured *openAIAudioTranscriptionRequest
	runLocalAudioTranscription = func(_ context.Context, req *openAIAudioTranscriptionRequest) (*localAudioTranscriptionResponse, *interfaces.ErrorMessage) {
		captured = req
		return &localAudioTranscriptionResponse{
			ContentType: "application/json; charset=utf-8",
			Body:        []byte(`{"text":"你好 Codex"}`),
		}, nil
	}

	base := handlers.NewBaseAPIHandlers(&sdkconfig.SDKConfig{}, nil)
	h := NewOpenAIAPIHandler(base)
	router := gin.New()
	router.POST("/v1/audio/transcriptions", h.AudioTranscriptions)

	body := &bytes.Buffer{}
	writer := multipart.NewWriter(body)
	_ = writer.WriteField("model", "whisper-1")
	_ = writer.WriteField("language", "zh")
	_ = writer.WriteField("prompt", "Codex CLIProxyAPI")
	_ = writer.WriteField("response_format", "json")
	_ = writer.WriteField("timestamp_granularities[]", "word")
	part, err := writer.CreateFormFile("file", "demo.wav")
	if err != nil {
		t.Fatalf("CreateFormFile: %v", err)
	}
	if _, err := part.Write([]byte("fake-audio")); err != nil {
		t.Fatalf("Write audio: %v", err)
	}
	if err := writer.Close(); err != nil {
		t.Fatalf("Close writer: %v", err)
	}

	req := httptest.NewRequest(http.MethodPost, "/v1/audio/transcriptions", body)
	req.Header.Set("Content-Type", writer.FormDataContentType())
	resp := httptest.NewRecorder()
	router.ServeHTTP(resp, req)

	if resp.Code != http.StatusOK {
		t.Fatalf("status = %d, want %d", resp.Code, http.StatusOK)
	}
	if got := strings.TrimSpace(resp.Body.String()); got != `{"text":"你好 Codex"}` {
		t.Fatalf("body = %q", got)
	}
	if captured == nil {
		t.Fatalf("runner did not receive request")
	}
	if captured.Model != "whisper-1" {
		t.Fatalf("model = %q, want whisper-1", captured.Model)
	}
	if captured.Language != "zh" {
		t.Fatalf("language = %q, want zh", captured.Language)
	}
	if captured.Prompt != "Codex CLIProxyAPI" {
		t.Fatalf("prompt = %q", captured.Prompt)
	}
	if captured.ResponseFormat != "json" {
		t.Fatalf("response_format = %q, want json", captured.ResponseFormat)
	}
	if len(captured.TimestampGranularites) != 1 || captured.TimestampGranularites[0] != "word" {
		t.Fatalf("timestamp granularities = %#v, want [word]", captured.TimestampGranularites)
	}
}

func TestOpenAIAudioTranscriptionsRejectsUnknownModel(t *testing.T) {
	gin.SetMode(gin.TestMode)

	base := handlers.NewBaseAPIHandlers(&sdkconfig.SDKConfig{}, nil)
	h := NewOpenAIAPIHandler(base)
	router := gin.New()
	router.POST("/v1/audio/transcriptions", h.AudioTranscriptions)

	body := &bytes.Buffer{}
	writer := multipart.NewWriter(body)
	_ = writer.WriteField("model", "not-a-real-model")
	part, err := writer.CreateFormFile("file", "demo.wav")
	if err != nil {
		t.Fatalf("CreateFormFile: %v", err)
	}
	if _, err := part.Write([]byte("fake-audio")); err != nil {
		t.Fatalf("Write audio: %v", err)
	}
	if err := writer.Close(); err != nil {
		t.Fatalf("Close writer: %v", err)
	}

	req := httptest.NewRequest(http.MethodPost, "/v1/audio/transcriptions", body)
	req.Header.Set("Content-Type", writer.FormDataContentType())
	resp := httptest.NewRecorder()
	router.ServeHTTP(resp, req)

	if resp.Code != http.StatusBadRequest {
		t.Fatalf("status = %d, want %d", resp.Code, http.StatusBadRequest)
	}
	if !strings.Contains(resp.Body.String(), "unsupported transcription model") {
		t.Fatalf("unexpected error body: %s", resp.Body.String())
	}
}

func TestOpenAIModelsIncludesLocalTranscriptionModels(t *testing.T) {
	base := handlers.NewBaseAPIHandlers(&sdkconfig.SDKConfig{}, nil)
	h := NewOpenAIAPIHandler(base)
	models := h.Models()

	encoded, err := json.Marshal(models)
	if err != nil {
		t.Fatalf("Marshal models: %v", err)
	}

	for _, modelID := range []string{"whisper-1", "gpt-4o-mini-transcribe", "gpt-4o-transcribe"} {
		if !gjson.GetBytes(encoded, `#(id=="`+modelID+`")`).Exists() {
			t.Fatalf("model %q not found in list", modelID)
		}
	}
}
