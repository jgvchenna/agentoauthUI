"""Application configuration loaded from environment / `.env`.

Nothing secret is hard-coded here. Values are read from the environment at
runtime; a local `.env` file (gitignored, never committed) supplies them for
development. See `.env.example` for the required keys.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Optional


class ConfigError(RuntimeError):
    """Raised when required configuration is missing or invalid."""


def _load_dotenv(path: str = ".env") -> None:
    """Best-effort loader for a simple `.env` file (no external dependency).

    Existing environment variables take precedence over values in `.env`.
    Lines starting with `#` and blank lines are ignored. `KEY=value` and
    `KEY="value"` / `KEY='value'` are supported.
    """
    if not os.path.exists(path):
        return
    try:
        with open(path, "r", encoding="utf-8") as fh:
            for raw in fh:
                line = raw.strip()
                if not line or line.startswith("#"):
                    continue
                if "=" not in line:
                    continue
                key, _, value = line.partition("=")
                key = key.strip()
                value = value.strip().strip('"').strip("'")
                if key and key not in os.environ:
                    os.environ[key] = value
    except OSError:
        # A missing or unreadable `.env` is not fatal; env vars may still be set.
        pass


_load_dotenv()


@dataclass(frozen=True)
class AgentCoreConfig:
    """Resolved configuration for Cognito + AgentCore Runtime."""

    aws_region: str
    cognito_domain: str
    cognito_client_id: str
    cognito_client_secret: str
    redirect_uri: str
    oauth_scopes: list[str]
    agent_runtime_arn: str
    runtime_qualifier: str
    callback_port: int

    @property
    def runtime_url(self) -> str:
        from urllib.parse import quote

        return (
            "https://bedrock-agentcore.{region}.amazonaws.com"
            "/runtimes/{arn}/invocations?qualifier={qualifier}"
        ).format(
            region=self.aws_region,
            arn=quote(self.agent_runtime_arn, safe=""),
            qualifier=quote(self.runtime_qualifier, safe=""),
        )


REQUIRED_KEYS = (
    "COGNITO_DOMAIN",
    "COGNITO_CLIENT_ID",
    "COGNITO_CLIENT_SECRET",
    "AGENT_RUNTIME_ARN",
)


def load_config() -> AgentCoreConfig:
    """Load and validate configuration from the environment.

    Raises :class:`ConfigError` with a user-friendly message if any required
    value is missing, so the UI can show a clear setup prompt instead of a
    traceback.
    """
    missing = [k for k in REQUIRED_KEYS if not os.environ.get(k)]
    if missing:
        raise ConfigError(
            "Missing required configuration: " + ", ".join(missing) +
            ". Copy `.env.example` to `.env`, fill in your values, and restart."
        )

    return AgentCoreConfig(
        aws_region=os.environ.get("AWS_REGION", "ap-south-1"),
        cognito_domain=os.environ["COGNITO_DOMAIN"].rstrip("/"),
        cognito_client_id=os.environ["COGNITO_CLIENT_ID"],
        cognito_client_secret=os.environ["COGNITO_CLIENT_SECRET"],
        redirect_uri=os.environ.get("REDIRECT_URI", "http://localhost:8765/callback"),
        oauth_scopes=os.environ.get("OAUTH_SCOPES", "openid email").split(),
        agent_runtime_arn=os.environ["AGENT_RUNTIME_ARN"],
        runtime_qualifier=os.environ.get("RUNTIME_QUALIFIER", "DEFAULT"),
        callback_port=int(os.environ.get("CALLBACK_PORT", "8765")),
    )
