"""Command-line interface.

    riskpipe run        ingest -> validate -> features -> regimes -> risk -> backtest -> store -> charts
    riskpipe brief      generate today's guarded risk briefing (reports/briefing_<date>.md)
    riskpipe ask "..."  ask the risk assistant a question
    riskpipe eval       evaluate the assistant on the golden set (non-zero exit if below threshold)
    riskpipe index      (re)build the RAG vector index

Global options: --config PATH, --source {yfinance,synthetic}, --provider {mock,gemini,vertex}
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import sys

from dotenv import load_dotenv

from riskpipe.config import Config, load_config


def _cfg(args) -> Config:
    overrides = {}
    if args.source:
        overrides["data.source"] = args.source
    if args.provider:
        overrides["llm.provider"] = args.provider
    if dataset := os.environ.get("RISKPIPE_BIGQUERY_DATASET"):
        overrides["storage.bigquery_dataset"] = dataset
    return load_config(args.config, **overrides)


def _genai(cfg: Config):
    from riskpipe.genai.facts import load_facts
    from riskpipe.genai.llm import get_client
    from riskpipe.genai.prompting import CallLogger

    results = cfg.path(cfg.reporting.reports_dir) / "latest_results.json"
    if not results.exists():
        sys.exit("no results yet -- run `riskpipe run` first")
    return get_client(cfg.llm), load_facts(results), CallLogger(cfg.path(cfg.storage.db_path))


def _assistant(cfg: Config):
    from riskpipe.genai.assistant import RiskAssistant
    from riskpipe.genai.rag import VectorIndex

    client, facts, logger = _genai(cfg)
    rag = cfg.llm.rag
    index = VectorIndex.load_or_build(cfg.path(rag.docs_dir), cfg.path(rag.index_path), client,
                                      rag.chunk_chars, rag.chunk_overlap)
    return RiskAssistant(client, index, facts, logger=logger, top_k=rag.top_k,
                         max_retries=cfg.llm.max_retries, temperature=cfg.llm.temperature)


def cmd_run(cfg: Config, args) -> int:
    from riskpipe.pipeline import run_pipeline
    from riskpipe.reporting import render_all

    res = run_pipeline(cfg, refresh=args.refresh)
    best = res["backtest"]["best_methods"]["0.99"]
    charts = [] if args.no_charts else render_all(cfg, best["lowest_quantile_loss"])
    r95 = res["risk"]["all_days"]["0.95"]["historical"]
    print(f"run {res['run']['run_id']}: {res['data']['first_date']} -> {res['data']['last_date']} "
          f"({res['data']['trading_days']:,} days)")
    print(f"  current regime: {res['regimes']['current_regime']} (since {res['regimes']['current_regime_since']})")
    print(f"  95% VaR / ES (historical, all days): {r95['var']:.2%} / {r95['es']:.2%}")
    for c, b in res["backtest"]["best_methods"].items():
        print(f"  backtest {float(c):.0%}: best passing = {b['best_passing']}, "
              f"lowest loss = {b['lowest_quantile_loss']}")
    print(f"  tables: {res['run']['table_rows']}")
    if charts:
        print(f"  charts: {', '.join(p.name for p in charts)}")
    return 0


def cmd_brief(cfg: Config, args) -> int:
    from riskpipe.genai.briefing import generate_briefing, save_briefing, to_markdown

    client, facts, logger = _genai(cfg)
    res = generate_briefing(client, facts, logger=logger, max_retries=cfg.llm.max_retries,
                            temperature=cfg.llm.temperature)
    out = save_briefing(res, facts["as_of_date"].display, cfg.path(cfg.reporting.reports_dir))
    print(to_markdown(res, facts["as_of_date"].display))
    print(f"saved to {out}")
    return 0


def cmd_ask(cfg: Config, args) -> int:
    res = _assistant(cfg).ask(args.question)
    print(f"[route: {res.route} | status: {res.status}]")
    print(res.answer.answer)
    if res.answer.citations:
        print("sources:", ", ".join(res.answer.citations))
    if res.guardrail and not res.guardrail.passed:
        print("guardrail violations:", ", ".join(res.guardrail.violations))
    return 0


def cmd_eval(cfg: Config, args) -> int:
    from riskpipe.evals.runner import run_evals

    assistant = _assistant(cfg)
    report = cfg.path(cfg.reporting.reports_dir) / f"eval_report_{assistant.client.provider}.md"
    ok, metrics, _ = run_evals(assistant, db_path=cfg.path(cfg.storage.db_path), report_path=report)
    print(json.dumps({k: (round(v, 3) if v is not None else None) for k, v in metrics.items()}, indent=2))
    print(f"report: {report}\n{'PASS' if ok else 'FAIL: below threshold'}")
    return 0 if ok else 1


def cmd_index(cfg: Config, args) -> int:
    from riskpipe.genai.llm import get_client
    from riskpipe.genai.rag import VectorIndex

    rag = cfg.llm.rag
    idx = VectorIndex.build(cfg.path(rag.docs_dir), get_client(cfg.llm), rag.chunk_chars, rag.chunk_overlap)
    idx.save(cfg.path(rag.index_path))
    print(f"indexed {len(idx.chunks)} chunks with {idx.embedding_model}")
    return 0


def main(argv: list[str] | None = None) -> int:
    load_dotenv()
    p = argparse.ArgumentParser(prog="riskpipe", description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--config", default=None)
    p.add_argument("--source", choices=["yfinance", "synthetic"])
    p.add_argument("--provider", choices=["mock", "gemini", "vertex"])
    p.add_argument("-v", "--verbose", action="store_true")
    sub = p.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("--refresh", action="store_true", help="ignore the price cache")
    r.add_argument("--no-charts", action="store_true")
    sub.add_parser("brief")
    a = sub.add_parser("ask")
    a.add_argument("question")
    sub.add_parser("eval")
    sub.add_parser("index")
    args = p.parse_args(argv)
    logging.basicConfig(level=logging.INFO if args.verbose else logging.WARNING,
                        format="%(levelname)s %(name)s: %(message)s")
    cfg = _cfg(args)
    return {"run": cmd_run, "brief": cmd_brief, "ask": cmd_ask, "eval": cmd_eval,
            "index": cmd_index}[args.cmd](cfg, args)


if __name__ == "__main__":
    sys.exit(main())
