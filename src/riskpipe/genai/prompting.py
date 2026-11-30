"""Prompt registry and LLM-call logging (LLMOps plumbing)."""

from __future__ import annotations

import hashlib
import re
import uuid
from dataclasses import dataclass
from datetime import UTC, datetime
from importlib import resources
from pathlib import Path

from riskpipe import storage
from riskpipe.genai.guardrails import GuardrailResult
from riskpipe.genai.llm import LLMResponse


@dataclass(frozen=True)
class Prompt:
    name: str
    version: str
    template: str

    @property
    def sha(self) -> str:
        return hashlib.sha256(self.template.encode()).hexdigest()[:10]

    def render(self, **kwargs) -> str:
        out = self.template
        for k, v in kwargs.items():
            out = out.replace("{" + k + "}", str(v))
        return out


def load_prompt(name: str, version: str | None = None) -> Prompt:
    """Load ``prompts/<name>_v<N>.md``; the highest version unless one is pinned."""
    folder = resources.files("riskpipe.genai") / "prompts"
    candidates = {}
    for entry in folder.iterdir():
        m = re.fullmatch(rf"{name}_v(\d+)\.md", entry.name)
        if m:
            candidates[int(m.group(1))] = entry
    if not candidates:
        raise FileNotFoundError(f"no prompt named {name!r}")
    v = int(version.lstrip("v")) if version else max(candidates)
    return Prompt(name, f"v{v}", candidates[v].read_text(encoding="utf-8"))


class CallLogger:
    """Appends one row per model call to ``llm_calls`` (latency, tokens, guardrail outcome)."""

    def __init__(self, db_path: str | Path | None):
        self.db_path = db_path

    def log(self, task: str, prompt: Prompt, resp: LLMResponse, guard: GuardrailResult,
            attempt: int) -> None:
        if not self.db_path:
            return
        with storage.connect(self.db_path) as con:
            storage.ensure_audit_tables(con)
            con.execute(
                "insert into llm_calls values (?,?,?,?,?,?,?,?,?,?,?,?,?)",
                [uuid.uuid4().hex[:12], datetime.now(UTC).strftime("%Y-%m-%d %H:%M:%S"), task,
                 resp.provider, resp.model, prompt.name, f"{prompt.version}@{prompt.sha}",
                 round(resp.latency_ms, 1), resp.input_tokens, resp.output_tokens, guard.status,
                 ";".join(guard.violations), attempt])
