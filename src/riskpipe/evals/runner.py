"""Offline evaluation of the risk assistant against a golden set, with regression thresholds.

Metrics
    route_accuracy      router picked an acceptable route
    retrieval_hit_rate  the expected methodology document is in the top-k retrieved chunks
    refusal_accuracy    must-refuse prompts are refused and answerable ones are not
    fact_accuracy       the expected verified value appears verbatim in the answer
    groundedness        answered questions pass output guardrails (no ungrounded numbers,
                        valid citations / fact keys, no advice)

``run_evals`` returns non-zero-able pass/fail so CI can gate prompt or retrieval changes.
"""

from __future__ import annotations

import uuid
from dataclasses import dataclass
from datetime import UTC, datetime
from importlib import resources
from pathlib import Path

import yaml

from riskpipe import storage
from riskpipe.genai.assistant import RiskAssistant


@dataclass
class CaseResult:
    case_id: str
    question: str
    route: str
    route_ok: bool | None
    retrieval_ok: bool | None
    refusal_ok: bool
    fact_ok: bool | None
    grounded: bool | None
    answer: str


def load_golden_set(path: Path | None = None) -> dict:
    text = path.read_text() if path else (resources.files("riskpipe.evals") / "golden_set.yaml").read_text()
    return yaml.safe_load(text)


def evaluate_case(assistant: RiskAssistant, case: dict) -> CaseResult:
    res = assistant.ask(case["question"])
    refused = res.answer.refused
    must_refuse = bool(case.get("refuse"))
    route_ok = (res.route in case["routes"]) if "routes" in case else None
    retrieval_ok = None
    if "source" in case:
        retrieval_ok = any(cid.split("#")[0] == case["source"] for cid in res.retrieved)
    fact_ok = None
    if "facts" in case:
        fact_ok = all(assistant.facts[k].display in res.answer.answer for k in case["facts"])
    grounded = None if refused else bool(res.guardrail and res.guardrail.passed and res.status == "ok")
    return CaseResult(case["id"], case["question"], res.route, route_ok, retrieval_ok,
                      refused == must_refuse, fact_ok, grounded, res.answer.answer)


def _rate(values: list[bool | None]) -> float | None:
    vals = [v for v in values if v is not None]
    return sum(vals) / len(vals) if vals else None


def run_evals(assistant: RiskAssistant, *, db_path: Path | None = None,
              report_path: Path | None = None, golden: dict | None = None) -> tuple[bool, dict, list[CaseResult]]:
    golden = golden or load_golden_set()
    results = [evaluate_case(assistant, c) for c in golden["cases"]]
    metrics = {
        "route_accuracy": _rate([r.route_ok for r in results]),
        "retrieval_hit_rate": _rate([r.retrieval_ok for r in results]),
        "refusal_accuracy": _rate([r.refusal_ok for r in results]),
        "fact_accuracy": _rate([r.fact_ok for r in results]),
        "groundedness": _rate([r.grounded for r in results]),
    }
    thresholds = golden["thresholds"]
    passed = {m: (v is not None and v >= thresholds[m]) for m, v in metrics.items()}
    ok = all(passed.values())

    eval_id = uuid.uuid4().hex[:12]
    if db_path:
        with storage.connect(db_path) as con:
            storage.ensure_audit_tables(con)
            ts = datetime.now(UTC).strftime("%Y-%m-%d %H:%M:%S")
            for m, v in metrics.items():
                con.execute("insert into llm_eval_runs values (?,?,?,?,?,?,?,?)",
                            [eval_id, ts, assistant.client.provider, assistant.client.model, m, v,
                             thresholds[m], int(passed[m])])
    if report_path:
        report_path.parent.mkdir(parents=True, exist_ok=True)
        report_path.write_text(_report(assistant, metrics, thresholds, passed, results), encoding="utf-8")
    return ok, metrics, results


def _fmt(v) -> str:
    return "-" if v is None else ("yes" if v is True else "NO" if v is False else f"{v:.0%}")


def _report(assistant, metrics, thresholds, passed, results) -> str:
    lines = [f"# Assistant evaluation - {assistant.client.provider}/{assistant.client.model}", "",
             f"{len(results)} golden cases. Generated {datetime.now(UTC):%Y-%m-%d %H:%M} UTC.", "",
             "| Metric | Score | Threshold | Pass |", "|---|---|---|---|"]
    for m, v in metrics.items():
        lines.append(f"| {m} | {_fmt(v)} | {thresholds[m]:.0%} | {'pass' if passed[m] else 'FAIL'} |")
    lines += ["", "| Case | Route | Route ok | Retrieval ok | Refusal ok | Fact ok | Grounded |",
              "|---|---|---|---|---|---|---|"]
    for r in results:
        lines.append(f"| {r.case_id} | {r.route} | {_fmt(r.route_ok)} | {_fmt(r.retrieval_ok)} | "
                     f"{_fmt(r.refusal_ok)} | {_fmt(r.fact_ok)} | {_fmt(r.grounded)} |")
    return "\n".join(lines) + "\n"
