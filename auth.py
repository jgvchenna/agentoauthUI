"""Cognito OAuth 2.0 Authorization Code + PKCE authentication.

This mirrors the proven flow in ``cognito_agentcore_pkce_login.ipynb``:

1. Generate a PKCE code verifier/challenge and an OAuth state value.
2. Open the Cognito Managed Login authorize URL in the browser.
3. Capture the authorization code on a local callback server.
4. Exchange the code for tokens using HTTP Basic client auth
   (``client_secret_basic``) because the app client has a secret.
5. Persist the access token (with expiry) to a local file; reuse it until it
   expires, then re-authenticate.

The client secret is read from the environment (`.env` at runtime) and is never
hard-coded or committed. Only the *access token* (not the ID token) is used to
call AgentCore, matching the notebook.
"""

from __future__ import annotations

import base64
import hashlib
import json
import os
import secrets
import threading
import time
from dataclasses import dataclass
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from urllib.parse import urlencode, urlparse
from datetime import datetime, timezone

import requests
from requests.auth import HTTPBasicAuth

from config import AgentCoreConfig


class AuthError(RuntimeError):
    """Raised when Cognito authentication fails."""


DEFAULT_TOKEN_FILE = Path.home() / ".cognito_agentcore_tokens.json"
CALLBACK_PATH = "/callback"


def create_pkce_pair() -> tuple[str, str]:
    """Return ``(code_verifier, code_challenge)`` using the S256 method."""
    verifier = secrets.token_urlsafe(64)
    digest = hashlib.sha256(verifier.encode("ascii")).digest()
    challenge = (
        base64.urlsafe_b64encode(digest).decode("ascii").rstrip("=")
    )
    return verifier, challenge


def build_authorize_url(
    config: AgentCoreConfig,
    state: str,
    code_challenge: str,
) -> str:
    """Build the Cognito authorization endpoint URL."""
    params = {
        "response_type": "code",
        "client_id": config.cognito_client_id,
        "redirect_uri": config.redirect_uri,
        "scope": " ".join(config.oauth_scopes),
        "state": state,
        "code_challenge": code_challenge,
        "code_challenge_method": "S256",
    }
    return config.cognito_domain.rstrip("/") + "/oauth2/authorize?" + urlencode(params)


def exchange_code_for_tokens(
    config: AgentCoreConfig,
    code: str,
    code_verifier: str,
) -> dict:
    """Exchange an authorization code for tokens (``client_secret_basic``).

    The client secret is sent via HTTP Basic Authorization header, never in the
    URL or request body.
    """
    token_url = config.cognito_domain.rstrip("/") + "/oauth2/token"
    response = requests.post(
        token_url,
        headers={"Content-Type": "application/x-www-form-urlencoded"},
        auth=HTTPBasicAuth(config.cognito_client_id, config.cognito_client_secret),
        data={
            "grant_type": "authorization_code",
            "code": code,
            "redirect_uri": config.redirect_uri,
            "code_verifier": code_verifier,
        },
        timeout=30,
    )
    if not response.ok:
        # Do not print credentials or tokens; keep the body small for diagnosis.
        raise AuthError(
            f"Token exchange failed (HTTP {response.status_code}): "
            f"{response.text[:1500]}"
        )
    return response.json()


class _CallbackHandler(BaseHTTPRequestHandler):
    """Captures the OAuth callback on a single request, then stops."""

    result: dict = {}

    def do_GET(self) -> None:  # noqa: N802 (http.server override)
        parsed = urlparse(self.path)
        if parsed.path != CALLBACK_PATH:
            self.send_error(404, "Unexpected callback path")
            return
        params = {}
        if parsed.query:
            for part in parsed.query.split("&"):
                if "=" in part:
                    k, v = part.split("=", 1)
                    params[k] = v
        returned_state = params.get("state", "")
        code = params.get("code", "")
        error = params.get("error", "")
        error_description = params.get("error_description", "")

        page = (
            "<html><body><h3>Login callback received.</h3>"
            "<p>You can close this tab and return to the app.</p></body></html>"
        )
        self.send_response(200)
        self.send_header("Content-Type", "text/html; charset=utf-8")
        self.end_headers()
        self.wfile.write(page.encode("utf-8"))

        if error:
            self.result["error"] = f"{error}: {error_description}"
        elif not code:
            self.result["error"] = "No authorization code was returned."
        elif returned_state != self.result.get("expected_state"):
            self.result["error"] = "OAuth state validation failed."
        else:
            self.result["code"] = code

    def log_message(self, format, *args):  # noqa: A002 (http.server override)
        # Do not log callback URLs or authorization codes.
        pass


class TokenStore:
    """Reads/writes bearer tokens to a local JSON file with expiry tracking."""

    def __init__(self, path: Path = DEFAULT_TOKEN_FILE) -> None:
        self.path = path

    def load(self) -> dict | None:
        if not self.path.exists():
            return None
        try:
            return json.loads(self.path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            return None

    def save(self, tokens: dict) -> None:
        record = dict(tokens)
        record["expires_at_utc"] = (
            datetime.now(timezone.utc).timestamp()
            + int(tokens.get("expires_in", 3600))
        )
        record["cognito_domain"] = str(self.path.parent)  # placeholder; set by caller if needed
        tmp = self.path.with_suffix(".tmp")
        tmp.write_text(json.dumps(record, indent=2), encoding="utf-8")
        try:
            os.chmod(tmp, 0o600)
        except OSError:
            pass
        tmp.replace(self.path)
        try:
            os.chmod(self.path, 0o600)
        except OSError:
            pass

    @staticmethod
    def is_expired(tokens: dict, skew_seconds: int = 60) -> bool:
        expires_at = float(tokens.get("expires_at_utc", 0))
        return datetime.now(timezone.utc).timestamp() >= expires_at - skew_seconds


class CognitoAuth:
    """High-level Cognito auth: obtain and refresh a valid access token."""

    def __init__(
        self,
        config: AgentCoreConfig,
        token_store: TokenStore | None = None,
    ) -> None:
        self.config = config
        self.token_store = token_store or TokenStore()

    def get_access_token(self) -> str | None:
        """Return a valid cached access token, or ``None`` if re-login is needed."""
        tokens = self.token_store.load()
        if not tokens:
            return None
        if TokenStore.is_expired(tokens):
            return None
        return tokens.get("access_token")

    def login(self) -> str:
        """Run the full authorization-code + PKCE flow and return the access token.

        This blocks until the callback arrives (or a timeout). It opens the
        Cognito login page in the default browser.
        """
        code_verifier, code_challenge = create_pkce_pair()
        state = secrets.token_urlsafe(32)

        callback_host = urlparse(self.config.redirect_uri).hostname or "127.0.0.1"
        callback_port = self.config.callback_port

        _CallbackHandler.result = {}
        _CallbackHandler.result["expected_state"] = state

        server = HTTPServer((callback_host, callback_port), _CallbackHandler)
        server.timeout = 600  # 10 minutes
        stop = threading.Event()

        def serve() -> None:
            while not stop.is_set():
                server.handle_request()  # handles one request then returns

        thread = threading.Thread(target=serve, daemon=True)
        thread.start()

        authorize_url = build_authorize_url(self.config, state, code_challenge)

        # Launch the browser in a non-blocking way; the callback server waits.
        import webbrowser

        webbrowser.open(authorize_url)

        deadline = time.time() + 600
        while time.time() < deadline:
            if "error" in _CallbackHandler.result:
                stop.set()
                server.server_close()
                thread.join(timeout=5)
                raise AuthError(_CallbackHandler.result["error"])
            if "code" in _CallbackHandler.result:
                break
            time.sleep(0.5)
        else:
            stop.set()
            server.server_close()
            thread.join(timeout=5)
            raise AuthError(
                "No callback received within 10 minutes. Re-run login and try again."
            )

        code = _CallbackHandler.result["code"]
        stop.set()
        server.server_close()
        thread.join(timeout=5)

        tokens = exchange_code_for_tokens(self.config, code, code_verifier)
        self.token_store.save(tokens)
        return tokens["access_token"]
