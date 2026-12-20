"""opencode-go relay client (SDK, never urllib — raw requests hit Cloudflare-1010).

Auth: key from ~/.local/share/opencode/auth.json['opencode-go'] (never printed).
Routing: x-opencode-session header required — a minted UUID works; kept
stable per client and logged in the manifest for reproducibility.
"""

from __future__ import annotations

import json
import time
import uuid
from pathlib import Path

from openai import OpenAI

BASE_URL = "https://opencode.ai/zen/go/v1"
AUTH_PATH = Path.home() / ".local" / "share" / "opencode" / "auth.json"


def _relay_key() -> str:
    auth = json.loads(AUTH_PATH.read_text())
    key = auth.get("opencode-go", {}).get("key", "")
    if not key:
        raise RuntimeError("opencode-go key missing in auth.json")
    return key


def make_client(session_id: str | None = None) -> tuple[OpenAI, str]:
    """Client with a stable session id (logged per manifest record)."""
    sid = session_id or str(uuid.uuid4())
    client = OpenAI(
        base_url=BASE_URL,
        api_key=_relay_key(),
        default_headers={"x-opencode-session": sid},
        timeout=180.0,
    )
    return client, sid


def chat(
    client: OpenAI,
    model: str,
    system: str,
    user: str,
    max_tokens: int = 1024,
    temperature: float = 0.8,
    max_retries: int = 3,
) -> str:
    """One chat completion with retries on transient errors."""
    messages = [
        {"role": "system", "content": system},
        {"role": "user", "content": user},
    ]
    last: Exception | None = None
    for attempt in range(max_retries):
        try:
            resp = client.chat.completions.create(
                model=model,
                messages=messages,
                max_tokens=max_tokens,
                temperature=temperature,
            )
            content = resp.choices[0].message.content or ""
            if not content.strip():
                raise RuntimeError(
                    f"empty content from {model} "
                    f"(finish={resp.choices[0].finish_reason}) — raise max_tokens"
                )
            return content
        except Exception as exc:  # noqa: BLE001 — retry any transient relay error
            last = exc
            time.sleep(2 * (attempt + 1))
    raise RuntimeError(f"relay call failed after {max_retries} attempts: {last}")
