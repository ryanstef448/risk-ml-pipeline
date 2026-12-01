"""Generate -> validate -> self-correct loop shared by all LLM tasks."""

from __future__ import annotations

from collections.abc import Callable

from pydantic import BaseModel

from riskpipe.genai.guardrails import GuardrailResult
from riskpipe.genai.llm import LLMClient
from riskpipe.genai.prompting import CallLogger, Prompt


def guarded_generate(client: LLMClient, prompt: Prompt, rendered: str, *, system: str,
                     schema: type[BaseModel], check: Callable[[BaseModel], GuardrailResult],
                     logger: CallLogger, task: str, max_retries: int = 1, temperature: float = 0.2,
                     mock_payload: dict | None = None) -> tuple[BaseModel | None, GuardrailResult, int]:
    """Call the model; if output fails schema or guardrails, feed the violations back and retry.

    Returns (parsed output or None, final guardrail result, attempts used).
    """
    feedback = ""
    guard = GuardrailResult(False, ["not_run"])
    for attempt in range(1, max_retries + 2):
        resp = client.generate(rendered + feedback, system=system, schema=schema,
                               temperature=temperature, mock_payload=mock_payload)
        guard = GuardrailResult(False, ["schema_invalid"]) if resp.parsed is None else check(resp.parsed)
        logger.log(task, prompt, resp, guard, attempt)
        if guard.passed:
            return resp.parsed, guard, attempt
        feedback = ("\n\nYOUR PREVIOUS ANSWER WAS REJECTED BY AUTOMATED VALIDATION for: "
                    f"{', '.join(guard.violations)}. Use only numbers exactly as given in the "
                    "verified facts / context, valid fact keys and citation ids. Answer again.")
    return None, guard, max_retries + 1
