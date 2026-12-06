package main

import (
	"context"
	"encoding/json"
	"fmt"
	"io"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"strings"
	"testing"
	"time"

	tea "github.com/charmbracelet/bubbletea"
)

func testWebClient(server *httptest.Server) webClient {
	c := newWebClient("test-key")
	c.baseURL = server.URL
	return c
}

type webRoundTripper func(*http.Request) (*http.Response, error)

func (f webRoundTripper) RoundTrip(req *http.Request) (*http.Response, error) {
	return f(req)
}

func TestWebToolDispatchUsesTavilyKey(t *testing.T) {
	t.Setenv("TAVILY_API_KEY", "tavily-test-key")
	t.Setenv("OLLAMA_API_KEY", "different-key")
	original := http.DefaultTransport
	http.DefaultTransport = webRoundTripper(func(req *http.Request) (*http.Response, error) {
		if req.URL.String() != "https://api.tavily.com/search" || req.Header.Get("Authorization") != "Bearer saved-tavily-key" {
			t.Errorf("unexpected Tavily request: %s", req.URL)
		}
		return &http.Response{
			StatusCode: http.StatusOK,
			Status:     "200 OK",
			Header:     make(http.Header),
			Body:       io.NopCloser(strings.NewReader(`{"results":[{"title":"Go","url":"https://example.com","content":"snippet"}]}`)),
			Request:    req,
		}, nil
	})
	defer func() { http.DefaultTransport = original }()

	m := model{
		config:        Config{TavilyKey: "saved-tavily-key"},
		supportsTools: true, useTools: true, useWeb: true, sentTools: true, sentWeb: true,
		messages:     []ChatMessage{{Role: "AI"}},
		pendingCalls: []ToolCall{{ID: "call_1", Function: ToolCallFunction{Name: "web_search", Arguments: map[string]interface{}{"query": "Go"}}}},
	}
	result := m.runPendingTools()().(toolResultsMsg)
	if len(result.results) != 1 || result.results[0].ToolCallID != "call_1" || !strings.Contains(result.results[0].Content, "snippet") {
		t.Fatalf("Tavily result was not returned to the tool loop: %+v", result.results)
	}
	m.cancelStream()
}

func TestTavilyKeyScreenPersistence(t *testing.T) {
	isolate(t)
	t.Setenv("TAVILY_API_KEY", "env-key")
	m := model{config: Config{OpenRouterKey: "router-key", OpenAIKey: "openai-key", TavilyKey: "saved-key"}}
	for i := range m.keyInputs {
		m.keyInputs[i] = newKeyInput("")
	}
	m.openKeys()
	if m.keyInputs[2].Value() != "saved-key" {
		t.Fatal("saved Tavily key should populate the input")
	}
	m.width, m.height = 120, 40
	screen := m.keysScreen()
	if !strings.Contains(screen, "Tavily") || strings.Contains(screen, "saved-key") {
		t.Fatal("key screen should identify Tavily without exposing its key")
	}
	for _, key := range []tea.KeyType{tea.KeyTab, tea.KeyTab} {
		next, _ := m.Update(tea.KeyMsg{Type: key})
		m = next.(model)
	}
	if m.keyFocus != 2 {
		t.Fatal("Tab should reach the Tavily field")
	}
	next, _ := m.Update(tea.KeyMsg{Type: tea.KeyShiftTab})
	m = next.(model)
	if m.keyFocus != 1 {
		t.Fatal("Shift+Tab should move backwards")
	}
	next, _ = m.Update(tea.KeyMsg{Type: tea.KeyEnter})
	m = next.(model)
	if m.state != stateAPIKeys || m.keyFocus != 2 {
		t.Fatal("Enter on OpenAI should advance rather than save")
	}
	m.keyInputs[2].SetValue(" new-key ")
	next, _ = m.Update(tea.KeyMsg{Type: tea.KeyEnter})
	m = next.(model)
	cfg := loadConfig()
	if m.state != stateSelectModel || cfg.TavilyKey != "new-key" || cfg.OpenRouterKey != "router-key" || cfg.OpenAIKey != "openai-key" {
		t.Fatal("keys should persist when Enter is pressed on the last field")
	}
	info, err := os.Stat(getConfigPath())
	if err != nil || info.Mode().Perm() != 0600 {
		t.Fatal("saved keys must be owner-only")
	}
	m.config = cfg
	if m.webAPIKey() != "new-key" {
		t.Fatal("saved key should override the environment")
	}
	m.state, m.supportsTools = stateChat, true
	next, _ = m.Update(tea.KeyMsg{Type: tea.KeyRunes, Runes: []rune{'w'}, Alt: true})
	m = next.(model)
	if !m.useWeb {
		t.Fatal("saved key should enable web")
	}
	m.openKeys()
	m.keyInputs[2].SetValue("")
	m.saveKeys()
	m.config = loadConfig()
	if m.config.TavilyKey != "" || m.webAPIKey() != "env-key" {
		t.Fatal("clearing the saved key should restore environment fallback")
	}
	m.openKeys()
	m.keyInputs[2].SetValue("discarded-key")
	m.closeKeys()
	if loadConfig().TavilyKey != "" {
		t.Fatal("cancel should not save input")
	}
}

func TestKeySaveFailureKeepsScreenOpen(t *testing.T) {
	isolate(t)
	blocked := filepath.Join(t.TempDir(), "not-a-directory")
	if err := os.WriteFile(blocked, []byte("blocked"), 0600); err != nil {
		t.Fatal(err)
	}
	t.Setenv("XDG_CONFIG_HOME", blocked)
	m := model{config: Config{TavilyKey: "old-key"}}
	for i := range m.keyInputs {
		m.keyInputs[i] = newKeyInput("")
	}
	m.openKeys()
	m.keyInputs[2].SetValue("new-key")
	m.saveKeys()
	if m.state != stateAPIKeys || !m.statusIsError || m.config.TavilyKey != "old-key" {
		t.Fatal("failed save must keep the screen open and preserve the active key")
	}
}

func TestWebToolsRequests(t *testing.T) {
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.Method != http.MethodPost || r.Header.Get("Authorization") != "Bearer test-key" || r.Header.Get("Content-Type") != "application/json" {
			t.Errorf("unexpected request: %s %s %v", r.Method, r.URL, r.Header)
		}
		var body map[string]interface{}
		if err := json.NewDecoder(r.Body).Decode(&body); err != nil {
			t.Error(err)
		}
		switch r.URL.Path {
		case "/search":
			if body["query"] != "Go news" || body["max_results"] != float64(5) || body["search_depth"] != "basic" || body["auto_parameters"] != false {
				t.Errorf("unexpected search request: %v", body)
			}
			fmt.Fprint(w, `{"results":[{"title":"Go","url":"https://example.com","content":"A snippet"}]}`)
		case "/extract":
			urls, ok := body["urls"].([]interface{})
			if !ok || len(urls) != 1 || urls[0] != "https://example.com/article" || body["extract_depth"] != "basic" || body["format"] != "markdown" {
				t.Errorf("unexpected fetch request: %v", body)
			}
			fmt.Fprint(w, `{"results":[{"url":"https://example.com/article","raw_content":"Page text"}],"failed_results":[]}`)
		default:
			t.Errorf("unexpected endpoint: %s", r.URL.Path)
		}
	}))
	defer server.Close()

	c := testWebClient(server)
	for _, tc := range []struct {
		name string
		args map[string]interface{}
		want []string
	}{
		{"web_search", map[string]interface{}{"query": " Go news "}, []string{"Go", "https://example.com", "A snippet"}},
		{"web_fetch", map[string]interface{}{"url": "https://example.com/article"}, []string{"https://example.com/article", "Page text"}},
	} {
		got, err := c.run(context.Background(), tc.name, tc.args)
		if err != nil {
			t.Fatal(err)
		}
		for _, want := range tc.want {
			if !strings.Contains(got, want) {
				t.Errorf("%s result missing %q: %s", tc.name, want, got)
			}
		}
	}
}

func TestWebToolValidationAndErrors(t *testing.T) {
	var response string
	var status int
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.WriteHeader(status)
		fmt.Fprint(w, response)
	}))
	defer server.Close()
	c := testWebClient(server)
	for _, tc := range []struct {
		name string
		args map[string]interface{}
	}{
		{"web_search", nil},
		{"web_search", map[string]interface{}{"query": 123}},
		{"web_fetch", map[string]interface{}{"url": "file:///etc/passwd"}},
		{"web_fetch", map[string]interface{}{"url": "http://127.0.0.1/"}},
		{"web_fetch", map[string]interface{}{"url": "http://[::1]/"}},
		{"web_fetch", map[string]interface{}{"url": "https://user:pass@example.com/"}},
	} {
		if _, err := c.run(context.Background(), tc.name, tc.args); err == nil {
			t.Errorf("%s %v should fail", tc.name, tc.args)
		}
	}
	args := map[string]interface{}{"query": "test"}
	c.key = ""
	if _, err := c.run(context.Background(), "web_search", args); err == nil {
		t.Error("missing key should fail")
	}
	c.key = "test-key"
	status, response = http.StatusUnauthorized, `{"detail":{"error":"bad key"}}`
	if _, err := c.run(context.Background(), "web_search", args); err == nil || !strings.Contains(err.Error(), "401") || !strings.Contains(err.Error(), "bad key") {
		t.Errorf("expected HTTP error, got %v", err)
	}
	status, response = 432, `{"detail":{"error":"plan limit exceeded for test-key"}}`
	if _, err := c.run(context.Background(), "web_search", args); err == nil || !strings.Contains(err.Error(), "plan limit exceeded") || strings.Contains(err.Error(), "test-key") {
		t.Errorf("plan limit errors should include details without the key, got %v", err)
	}
	response = ""
	if _, err := c.run(context.Background(), "web_search", args); err == nil || !strings.Contains(err.Error(), "432") {
		t.Errorf("errors without details should still include the status, got %v", err)
	}
	status, response = http.StatusOK, `{}`
	if _, err := c.run(context.Background(), "web_search", args); err == nil {
		t.Error("missing results should fail")
	}
	response = `{"results":[]}`
	if got, err := c.run(context.Background(), "web_search", args); err != nil || got != "No search results." {
		t.Errorf("empty results: %q, %v", got, err)
	}
	response = strings.Repeat("x", maxWebResponseBytes+1)
	if _, err := c.run(context.Background(), "web_search", args); err == nil || !strings.Contains(err.Error(), "size limit") {
		t.Errorf("oversized response should fail, got %v", err)
	}
	response = `{"results":[{"url":"https://example.com/","raw_content":"` + strings.Repeat("a", maxAttachChars+1) + `"}],"failed_results":[]}`
	got, err := c.run(context.Background(), "web_fetch", map[string]interface{}{"url": "https://example.com/"})
	if err != nil || !strings.Contains(got, "[TRUNCATED]") || len(got) > maxAttachChars+100 {
		t.Errorf("long content was not bounded: length %d, error %v", len(got), err)
	}
	response = `{"results":[],"failed_results":[{"url":"https://example.com/","error":"Could not fetch page"}]}`
	if _, err := c.run(context.Background(), "web_fetch", map[string]interface{}{"url": "https://example.com/"}); err == nil || !strings.Contains(err.Error(), "Could not fetch page") {
		t.Errorf("per-URL extraction failure should be surfaced, got %v", err)
	}
	response = `{"results":[],"failed_results":[]}`
	if _, err := c.run(context.Background(), "web_fetch", map[string]interface{}{"url": "https://example.com/"}); err == nil {
		t.Error("empty extraction response should fail")
	}
	response = `{"results":[{"url":"https://example.com/"}],"failed_results":[]}`
	if _, err := c.run(context.Background(), "web_fetch", map[string]interface{}{"url": "https://example.com/"}); err == nil {
		t.Error("extraction result without content should fail")
	}
}

func TestWebToolCancellationAndRedirect(t *testing.T) {
	started := make(chan struct{})
	release := make(chan struct{})
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.URL.Path == "/search" {
			_, _ = io.Copy(io.Discard, r.Body)
			close(started)
			select {
			case <-r.Context().Done():
			case <-release:
			}
			return
		}
		http.Redirect(w, r, "/other", http.StatusFound)
	}))
	defer server.Close()
	defer close(release)
	c := testWebClient(server)
	ctx, cancel := context.WithCancel(context.Background())
	done := make(chan error, 1)
	go func() {
		_, err := c.run(ctx, "web_search", map[string]interface{}{"query": "test"})
		done <- err
	}()
	<-started
	cancel()
	select {
	case err := <-done:
		if err == nil {
			t.Error("cancelled request should fail")
		}
	case <-time.After(2 * time.Second):
		t.Fatal("request did not cancel")
	}
	if _, err := c.run(context.Background(), "web_fetch", map[string]interface{}{"url": "https://example.com"}); err == nil || !strings.Contains(err.Error(), "302") {
		t.Errorf("redirect should not be followed: %v", err)
	}
}

func TestWebToggleAndToolPermissions(t *testing.T) {
	t.Setenv("TAVILY_API_KEY", "")
	m := model{state: stateChat, supportsTools: true, useTools: true}
	altW := tea.KeyMsg{Type: tea.KeyRunes, Runes: []rune{'w'}, Alt: true}
	next, _ := m.Update(altW)
	m = next.(model)
	if m.useWeb || !strings.Contains(m.statusMsg, "TAVILY_API_KEY") {
		t.Fatalf("missing key should prevent enabling web: %+v", m)
	}
	t.Setenv("TAVILY_API_KEY", "test-key")
	next, _ = m.Update(altW)
	m = next.(model)
	if !m.useWeb {
		t.Fatal("web should be enabled")
	}
	names := func(web bool) string {
		var names []string
		for _, d := range toolDefsFor(web) {
			names = append(names, d.Function.Name)
		}
		return strings.Join(names, ",")
	}
	if strings.Contains(names(false), "web_search") || !strings.Contains(names(true), "web_search") || !strings.Contains(names(true), "web_fetch") {
		t.Fatal("web tool definitions do not follow the toggle")
	}

	m.sentTools, m.sentWeb = true, true
	m.useWeb = false
	m.messages = []ChatMessage{{Role: "AI"}}
	m.pendingCalls = []ToolCall{{ID: "call_1", Function: ToolCallFunction{Name: "web_search", Arguments: map[string]interface{}{"query": "test"}}}}
	cmd := m.runPendingTools()
	result := cmd().(toolResultsMsg)
	if len(result.results) != 1 || !strings.Contains(result.results[0].Content, "disabled") {
		t.Fatalf("disabled web tool executed: %+v", result.results)
	}

	m.sentWeb, m.useWeb = false, true
	m.messages = []ChatMessage{{Role: "AI"}}
	m.pendingCalls = []ToolCall{{Function: ToolCallFunction{Name: "web_fetch", Arguments: map[string]interface{}{"url": "https://example.com"}}}}
	result = m.runPendingTools()().(toolResultsMsg)
	if len(result.results) != 1 || !strings.Contains(result.results[0].Content, "disabled") {
		t.Fatal("a tool not advertised in the request must not execute")
	}
}

func TestToolResultsContinueConversation(t *testing.T) {
	run := make(chan struct{})
	call := ToolCall{ID: "call_1", Function: ToolCallFunction{Name: "web_search", Arguments: map[string]interface{}{"query": "Go"}}}
	m := model{
		models: []string{"test"}, supportsTools: true, useTools: true, useWeb: true,
		isThinking: true, toolRun: run, toolCalls: []ToolCall{call}, toolRounds: maxToolRounds - 1,
		messages:            []ChatMessage{{Role: "You", Content: "Find Go"}, {Role: "AI", ToolCalls: []ToolCall{call}}},
		liveBuilder:         &strings.Builder{},
		liveThinkingBuilder: &strings.Builder{},
		genStart:            time.Now(),
	}
	next, cmd := m.Update(toolResultsMsg{run: run, results: []ChatMessage{{Role: "Tool", ToolName: "web_search", ToolCallID: "call_1", Content: "result URL"}}})
	m = next.(model)
	if cmd == nil || !m.isThinking || m.streamChan == nil || m.sentTools || m.sentWeb {
		t.Fatal("follow-up should start without tools after the last allowed round")
	}
	msgs := buildChatMessages(m.messages, "", nil)
	if len(msgs) != 3 || msgs[1].ToolCalls[0].ID != "call_1" || msgs[2].ToolCallID != "call_1" || msgs[2].Content != "result URL" {
		t.Fatalf("tool call and result must be included in follow-up: %+v", msgs)
	}
	cloud := toOpenAIMessages(msgs)
	if cloud[2].ToolCallID != "call_1" || cloud[2].Content != "result URL" {
		t.Fatalf("cloud follow-up must retain call IDs: %+v", cloud)
	}
	m.stopGeneration()
}

func TestDisablingWebStopsActiveToolRun(t *testing.T) {
	t.Setenv("TAVILY_API_KEY", "test-key")
	ctx, cancel := context.WithCancel(context.Background())
	m := model{
		state: stateChat, supportsTools: true, useTools: true, useWeb: true, isThinking: true,
		toolRun: make(chan struct{}), cancelStream: cancel,
		messages:  []ChatMessage{{Role: "AI"}},
		toolCalls: []ToolCall{{ID: "call_1", Function: ToolCallFunction{Name: "web_search"}}},
	}
	key := tea.KeyMsg{Type: tea.KeyRunes, Runes: []rune{'w'}, Alt: true}
	next, _ := m.Update(key)
	m = next.(model)
	if m.useWeb || m.isThinking || ctx.Err() == nil || m.toolRun != nil {
		t.Fatal("disabling web must cancel the active tool run")
	}
}

func TestCancelToolRunIgnoresLateResults(t *testing.T) {
	m := model{
		state: stateChat, isThinking: true, toolRun: make(chan struct{}),
		messages:  []ChatMessage{{Role: "AI", ToolCalls: []ToolCall{{ID: "call_1", Function: ToolCallFunction{Name: "web_fetch"}}}}},
		toolCalls: []ToolCall{{ID: "call_1", Function: ToolCallFunction{Name: "web_fetch"}}},
	}

	run := m.toolRun
	if !m.stopGeneration() {
		t.Fatal("tool run should be stoppable")
	}
	if m.isThinking || m.toolRun != nil || len(m.messages) != 3 || m.messages[1].ToolCallID != "call_1" {
		t.Fatalf("cancelled tool call must have a matching result: %+v", m)
	}
	next, cmd := m.Update(toolResultsMsg{run: run, results: []ChatMessage{{Role: "Tool", Content: "late"}}})
	if cmd != nil || len(next.(model).messages) != 3 {
		t.Fatal("late tool results must be ignored")
	}
}

func TestUnadvertisedToolsDoNotStartAnotherRound(t *testing.T) {
	stream := make(chan OllamaGenerateRes)
	call := ToolCall{ID: "call_1", Function: ToolCallFunction{Name: "web_search"}}
	m := model{
		isThinking: true, streamChan: stream,
		messages: []ChatMessage{{Role: "AI"}}, pendingCalls: []ToolCall{call},
	}
	next, _ := m.Update(streamDoneMsg{ch: stream})
	m = next.(model)
	if m.isThinking || m.toolRun != nil || len(m.messages) != 2 || m.messages[1].ToolCallID != "call_1" || !m.statusIsError {
		t.Fatalf("unadvertised tool calls should be rejected without a follow-up: %+v", m)
	}
}
