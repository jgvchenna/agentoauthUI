# AgentCore Chat — Streamlit frontend

A production-quality, ChatGPT-style Streamlit chat frontend for an existing
Amazon Bedrock AgentCore Runtime application backed by a Strands agent. The
Strands agent business logic is **not changed**; this frontend only drives the
deployed AgentCore Runtime through its real HTTPS endpoint.

## Integration contract (reused, not invented)

All endpoint, auth-mode, request-format, response-format, and streaming details
come from the existing notebook `cognito_agentcore_pkce_login.ipynb`:

| Concern | Value |
|---|---|
| Auth | Cognito OAuth 2.0 Authorization Code + PKCE; confidential client via HTTP Basic (`client_secret_basic`) |
| Token used | Cognito **access token** as `Authorization: Bearer <token>` (not the ID token) |
| AgentCore endpoint | `POST https://bedrock-agentcore.{region}.amazonaws.com/runtimes/{arn}/invocations?qualifier={qualifier}` |
| Request payload | `{"prompt": "<text>"}` |
| Session id header | `X-Amzn-Bedrock-AgentCore-Runtime-Session-Id: <session_id>` |
| Streaming | `text/event-stream` (SSE), consumed incrementally |
| Session continuity | AgentCore session id persisted locally and reused across turns |

Requirement note: the frontend does **not** assume a Cognito token alone
satisfies the Runtime's authentication. It performs the full OAuth flow to
obtain an access token trusted by the Runtime's JWT authorizer, and it treats
HTTP 401/403 as "re-authenticate" signals.

## Project layout

```
streamlit_app.py    # entry point: page config, auth gate, chat loop, error/retry
config.py           # env / .env loading + required-config validation
auth.py             # Cognito OAuth + PKCE, token persistence & expiry
agentcore.py        # AgentCore Runtime invoke + SSE streaming + error classification
session.py          # multi-conversation state + AgentCore session-id persistence
ui.py               # native chat UI (chat_message/chat_input/write_stream/status)
.env.example        # configuration template (copy to .env, never commit)
requirements.txt    # streamlit, requests
.gitignore          # excludes .env, secrets.toml, token/session files
README.md           # this file
tests/              # session-continuity and streaming tests
```

## Prerequisites

* Python 3.9+
* A deployed Bedrock AgentCore Runtime whose JWT authorizer trusts your Cognito
  user pool / app client (issuer + audience).
* A Cognito app client with:
  * Authorization code grant enabled
  * A client secret (confidential client)
  * `http://localhost:8765/callback` registered as an **allowed callback URL**
  * Scopes `openid email` (or your own via `OAUTH_SCOPES`)

## Local setup

1. Clone/copy this folder and open a terminal in it.

2. Create and activate a virtual environment (recommended):
   ```powershell
   python -m venv .venv
   .\.venv\Scripts\Activate.ps1
   ```

3. Install dependencies:
   ```powershell
   pip install -r requirements.txt
   ```

4. Configure environment:
   ```powershell
   copy .env.example .env
   ```
   Edit `.env` and fill in `COGNITO_DOMAIN`, `COGNITO_CLIENT_ID`,
   `COGNITO_CLIENT_SECRET`, `AGENT_RUNTIME_ARN`, `AWS_REGION`, and
   `RUNTIME_QUALIFIER`. `.env` is gitignored — never commit real values.

5. Run the app:
   ```powershell
   streamlit run streamlit_app.py
   ```
   Open the URL Streamlit prints (default `http://localhost:8501`).

6. Click **Log in with Cognito**. A browser tab opens to Cognito Managed Login;
   sign in, and you're redirected back to the local callback server which
   exchanges the code for tokens. Tokens are saved locally (file permissions
   restricted where supported) and reused until they expire.

## How it works

* **Authentication** — `auth.py` runs the PKCE authorize → local-callback →
  `client_secret_basic` token-exchange flow exactly as the notebook does. The
  client secret is read from `.env` at runtime and is never hard-coded or
  committed. The access token is cached with expiry and refreshed by re-running
  the login flow when it expires or a 401/403 comes back from AgentCore.
* **Chat** — `streamlit_app.py` renders history with `st.chat_message`, streams
  assistant answers with `st.write_stream` (token-by-token, with a cursor),
  and wraps each turn in a compact `st.status` "Thinking" indicator that
  completes when the stream ends. Errors, empty responses, and interrupted
  streams are caught and shown with a retry option.
* **Session continuity** — the AgentCore session id is sent on every invocation
  via `X-Amzn-Bedrock-AgentCore-Runtime-Session-Id` and persisted to a local
  file so it survives across messages and Streamlit restarts.
* **Multiple conversations** — each conversation keeps its own message history
  and AgentCore session id in session state. The sidebar lists recent chats
  (most-recent-first), lets you start a **New chat**, and switching conversations
  restores the right session id. Session state is per-browser-tab; conversations
  are not persisted server-side beyond the session-id mapping file.

## Error handling

* **Expired auth (401/403)** → logs you out and prompts to log in again.
* **Network error** → shows a network error with a **Try again** button that
  retries the same prompt without duplicating the user message.
* **Empty response** → shows an empty-response error with retry.
* **Interrupted stream** → shows "Interrupted" and lets you retry.

## Tests

Run the test suite:
```powershell
pip install pytest pytest-mock  # if not already installed
pytest tests/
```

* `tests/test_session_continuity.py` — AgentCore session id is preserved across
  messages within a conversation and distinct conversations keep distinct session
  ids.
* `tests/test_streaming.py` — SSE stream is consumed incrementally and error
  cases (401 → auth error, network failure, empty response) are classified.

## Security

* `.env`, `.streamlit/secrets.toml`, `.cognito_agentcore_tokens.json`, and
  `.agentcore_session_map.json` are gitignored. Tokens and session ids are
  bearer credentials — treat the token file as sensitive and do not share it.
* This is designed for local/desktop use. For a distributed deployment, move the
  confidential-client token exchange to a trusted backend and have the frontend
  present only a short-lived session cookie.

## License

Apache-2.0 (matching the bundled Streamlit skill). See the existing project
license for the agent itself.
