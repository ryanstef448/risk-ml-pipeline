"""Independent verification of the core numerics and of the published claims.

These tests do not reuse the package's own helpers to compute expected values: each
expectation is derived from a textbook formula or a from-scratch reimplementation, so a bug
in the package cannot be "confirmed" by the same bug in the test.

Sections
    1. Reference formulas  - Kupiec, Christoffersen, pinball loss, EWMA, FHS, VaR/ES, diagnostics
    2. Strict no-look-ahead - perturbing any day >= t must not move the forecast for t
    3. Guardrail semantics  - a printed number must be a correct rounding of a verified fact
    4. Real-data recompute  - portfolio stats and backtest counts recomputed from the price cache
    5. README claims        - every headline number in README.md matches reports/latest_results.json
"""

from __future__ import annotations

import json
import math
import re
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from scipy import stats

from riskpipe.backtest import (
    christoffersen_independence,
    ewma_sigma,
    kupiec_pof,
    quantile_loss,
    rolling_var_forecasts,
)
from riskpipe.genai.facts import Fact, build_facts
from riskpipe.genai.guardrails import check_numeric_grounding
from riskpipe.regimes import regime_diagnostics
from riskpipe.risk import historical_var_es, normal_var_es

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "reports" / "latest_results.json"
README = ROOT / "README.md"
ALL_METHODS = ["historical", "parametric_normal", "ewma_normal", "filtered_historical", "regime_conditional"]


# =============================================================== 1. reference formulas
def _xlogy(x: float, y: float) -> float:
    return 0.0 if x == 0 else x * math.log(y)


def _ref_kupiec(n: int, x: int, p: float) -> tuple[float, float]:
    pi = x / n
    ll0 = _xlogy(n - x, 1 - p) + _xlogy(x, p)
    ll1 = _xlogy(n - x, 1 - pi) + _xlogy(x, pi)
    lr = -2 * (ll0 - ll1)
    return lr, stats.chi2.sf(lr, 1)


@pytest.mark.parametrize("n,x,p", [(1000, 10, 0.01), (1000, 0, 0.01), (1000, 25, 0.01), (250, 4, 0.01),
                                   (3180, 153, 0.05), (3180, 234, 0.05), (500, 500, 0.05), (50, 1, 0.05)])
def test_kupiec_matches_textbook_formula(n, x, p):
    lr, pv = kupiec_pof(n, x, p)
    ref_lr, ref_p = _ref_kupiec(n, x, p)
    assert lr == pytest.approx(ref_lr, abs=1e-9)
    assert pv == pytest.approx(ref_p, abs=1e-9)


def _ref_christoffersen(e: np.ndarray) -> tuple[float, float]:
    t = {(a, b): 0 for a in (0, 1) for b in (0, 1)}
    for a, b in zip(e[:-1], e[1:], strict=True):
        t[(int(a), int(b))] += 1
    n00, n01, n10, n11 = t[(0, 0)], t[(0, 1)], t[(1, 0)], t[(1, 1)]
    pi0 = n01 / (n00 + n01)
    pi1 = n11 / (n10 + n11)
    pi = (n01 + n11) / (n00 + n01 + n10 + n11)
    ll0 = _xlogy(n00 + n10, 1 - pi) + _xlogy(n01 + n11, pi)
    ll1 = _xlogy(n00, 1 - pi0) + _xlogy(n01, pi0) + _xlogy(n10, 1 - pi1) + _xlogy(n11, pi1)
    lr = -2 * (ll0 - ll1)
    return lr, stats.chi2.sf(lr, 1)


@pytest.mark.parametrize("seed,rate", [(0, 0.05), (1, 0.01), (2, 0.2), (3, 0.5)])
def test_christoffersen_matches_textbook_formula(seed, rate):
    e = (np.random.default_rng(seed).random(2000) < rate).astype(int)
    e[100:104] = 1  # guarantee n11 > 0
    lr, pv = christoffersen_independence(e)
    ref_lr, ref_p = _ref_christoffersen(e)
    assert lr == pytest.approx(ref_lr, abs=1e-9)
    assert pv == pytest.approx(ref_p, abs=1e-9)


def test_pinball_loss_matches_definition():
    rng = np.random.default_rng(8)
    realized, var = rng.normal(0, 0.01, 500), np.abs(rng.normal(0.016, 0.002, 500))
    q, a = -var, 0.05
    ref = np.mean([(a - (y < qq)) * (y - qq) for y, qq in zip(realized, q, strict=True)])
    assert quantile_loss(realized, var, 0.95) == pytest.approx(ref, rel=1e-12)
    assert quantile_loss(realized, var, 0.95) >= 0


def test_ewma_sigma_follows_riskmetrics_recursion():
    r = pd.Series(np.random.default_rng(9).normal(0, 0.01, 300))
    lam = 0.94
    sig = ewma_sigma(r, lam).to_numpy()
    for t in range(1, len(r)):
        assert sig[t] ** 2 == pytest.approx(lam * sig[t - 1] ** 2 + (1 - lam) * r.iloc[t - 1] ** 2, rel=1e-12)


def test_historical_var_es_on_hand_checked_sample():
    # Losses 1..100 (in bp). 5% quantile with linear interpolation is between the 5th and 6th
    # worst observations: -95.05bp; the tail is the 5 worst days, mean loss 98bp.
    r = -np.arange(1, 101) / 10_000
    var, es = historical_var_es(r, 0.95)
    assert var == pytest.approx(np.quantile(r, 0.05) * -1)
    assert var == pytest.approx(0.009505)
    assert es == pytest.approx(np.mean([0.0100, 0.0099, 0.0098, 0.0097, 0.0096]))


def test_normal_es_matches_numerical_integration():
    mu, sigma, c = 0.0004, 0.011, 0.975
    var, es = normal_var_es(mu, sigma, c)
    assert var == pytest.approx(-stats.norm.ppf(1 - c, mu, sigma), rel=1e-12)
    xs = np.linspace(mu - 12 * sigma, -var, 200_001)
    dens = stats.norm.pdf(xs, mu, sigma)
    tail_mean = np.trapezoid(xs * dens, xs) / np.trapezoid(dens, xs)
    assert es == pytest.approx(-tail_mean, rel=1e-5)


def test_filtered_historical_matches_manual_computation():
    rng = np.random.default_rng(10)
    r = pd.Series(rng.standard_t(4, 300) * 0.01, index=pd.bdate_range("2020-01-01", periods=300),
                  name="portfolio_return")
    window, lam, c = 100, 0.94, 0.99
    fc = rolling_var_forecasts(r, pd.Series("A", index=r.index), window=window, confidence_levels=[c],
                               methods=["filtered_historical"], ewma_lambda=lam)
    # Independent EWMA: seed with the variance of the first 20 returns, then recurse.
    v = np.empty(len(r))
    v[0] = np.var(r.to_numpy()[:20])
    for t in range(1, len(r)):
        v[t] = lam * v[t - 1] + (1 - lam) * r.iloc[t - 1] ** 2
    s = np.sqrt(v)
    for t in (window, 200, 299):
        z = r.to_numpy()[t - window:t] / s[t - window:t]
        expected = -np.quantile(z, 1 - c) * s[t]
        got = fc.loc[fc.date == r.index[t], "var_forecast"].iloc[0]
        assert got == pytest.approx(expected, rel=1e-10)


def test_regime_diagnostics_on_hand_checked_sequence():
    d = regime_diagnostics(pd.Series([0, 0, 1, 1, 1, 0, 2, 2]), 3)
    assert d["share_of_days"] == {0: 3 / 8, 1: 3 / 8, 2: 2 / 8}
    assert d["mean_spell_days"] == {0: 1.5, 1: 3.0, 2: 2.0}
    # transitions from 0: 0->0, 0->1, 0->2 ; from 1: 1->1 x2, 1->0 ; from 2: 2->2
    assert d["transition_matrix"] == [[round(1 / 3, 4)] * 3, [round(1 / 3, 4), round(2 / 3, 4), 0.0],
                                      [0.0, 0.0, 1.0]]


# =============================================================== 2. strict no-look-ahead
@pytest.mark.parametrize("window", [10, 60])
def test_no_forecast_depends_on_same_day_or_future_data(window):
    """For every split point k: changing returns on days >= k and regime labels on days >= k
    must leave every forecast dated <= k unchanged (labels at k are only known after day k)."""
    n = 120
    rng = np.random.default_rng(11)
    idx = pd.bdate_range("2021-01-01", periods=n)
    r = pd.Series(rng.normal(0, 0.01, n), index=idx, name="portfolio_return")
    reg = pd.Series(rng.choice(["Calm", "Stress"], n), index=idx)
    kw = dict(window=window, confidence_levels=[0.95, 0.99], methods=ALL_METHODS)
    base = rolling_var_forecasts(r, reg, **kw)
    for k in (window, window + 1, window + 7, n - 1):
        r2, reg2 = r.copy(), reg.copy()
        r2.iloc[k:] = rng.normal(0, 0.05, n - k)
        reg2.iloc[k:] = "Stress" if reg.iloc[k] == "Calm" else "Calm"
        after = rolling_var_forecasts(r2, reg2, **kw)
        keep = base["date"] <= idx[k]
        np.testing.assert_allclose(base.loc[keep, "var_forecast"].to_numpy(),
                                   after.loc[after["date"] <= idx[k], "var_forecast"].to_numpy(),
                                   rtol=0, atol=0, err_msg=f"window={window} k={k}")


# =============================================================== 3. guardrail semantics
@pytest.fixture
def toy_facts():
    return {
        "var_95": Fact(0.016229, "fraction", "95% VaR"),
        "return_last_21d": Fact(-0.063294, "fraction", "21d return"),
        "backtest_days": Fact(3747, "count", "days"),
    }


@pytest.mark.parametrize("text", ["VaR is 1.62%.", "VaR is 1.6%.", "VaR is 1.623%.", "VaR is 0.0162.",
                                  "down -6.33% in a month", "down 6.33% in a month", "3,747 days", "3747 days"])
def test_grounding_accepts_correct_roundings(toy_facts, text):
    assert check_numeric_grounding(text, toy_facts) == []


@pytest.mark.parametrize("text", ["VaR is 1.63%.", "VaR is 1.61%.", "VaR is 16.2%.", "VaR is 1.7%.",
                                  "down 6.35% in a month", "3,760 days", "3,740 days", "VaR is 1.624%."])
def test_grounding_rejects_wrong_roundings(toy_facts, text):
    assert check_numeric_grounding(text, toy_facts) != []


@pytest.mark.parametrize("text,expected", [
    ("3747 days", [3747.0]), ("3,747 days", [3747.0]), ("12345 rows", [12345.0]),
    ("k = 1,2,3", [1.0, 2.0, 3.0]), ("$1,234.56 and 7.5%", [1234.56, 7.5]), ("-6.33%", [-6.33]),
])
def test_extract_numbers_reads_whole_numbers(text, expected):
    from riskpipe.genai.guardrails import extract_numbers

    assert [v for _, v, _ in extract_numbers(text)] == expected


# =============================================================== 4. real-data recompute
def _results() -> dict:
    if not RESULTS.exists():
        pytest.skip("no reports/latest_results.json")
    return json.loads(RESULTS.read_text())


def test_results_file_is_strict_json():
    """NaN is not valid JSON; BI tools, BigQuery loaders and JS clients reject it."""
    if not RESULTS.exists():
        pytest.skip("no reports/latest_results.json")

    def reject(token):
        raise ValueError(f"non-standard JSON constant {token}")

    json.loads(RESULTS.read_text(), parse_constant=reject)


def test_pipeline_writes_strict_json(cfg, pipeline_results):
    def reject(token):
        raise ValueError(f"non-standard JSON constant {token}")

    out = cfg.path(cfg.reporting.reports_dir) / "latest_results.json"
    parsed = json.loads(out.read_text(), parse_constant=reject)
    zones = {r["confidence"]: r["basel_zone"] for r in parsed["backtest"]["summary"]}
    assert zones[0.95] is None and zones[0.99] in {"green", "yellow", "red"}
    import sqlite3

    stored = sqlite3.connect(cfg.path(cfg.storage.db_path)).execute(
        "select results_json from pipeline_runs where status = 'success' order by rowid desc").fetchone()[0]
    json.loads(stored, parse_constant=reject)


def test_facts_never_hold_nan():
    facts = build_facts(json.loads(RESULTS.read_text())) if RESULTS.exists() else pytest.skip("no results")
    for k, f in facts.items():
        assert not (isinstance(f.value, float) and math.isnan(f.value)), k
        assert "nan" not in f.display.lower(), k


@pytest.fixture(scope="module")
def real():
    res = _results()
    if res["data"]["source"] != "yfinance":
        pytest.skip("latest results are not from real data")
    cache = sorted((ROOT / "data" / "raw").glob("prices_*.parquet"))
    if not cache:
        pytest.skip("no cached prices")
    px = pd.read_parquet(cache[-1]).pivot(index="date", columns="ticker", values="adj_close")
    px = px[px.index <= pd.Timestamp(res["data"]["last_date"])]
    w = pd.Series(res["data"]["weights"])
    port = (px.pct_change().dropna() * w[px.columns]).sum(axis=1)
    return res, px, port


def test_real_portfolio_stats_recomputed(real):
    res, px, port = real
    p = res["portfolio"]
    assert len(port) == res["data"]["trading_days"]
    assert f"{port.index.min():%Y-%m-%d}" == res["data"]["first_date"]
    growth = np.cumprod(1 + port.to_numpy())
    assert p["ann_return"] == pytest.approx(growth[-1] ** (252 / len(port)) - 1, rel=1e-9)
    assert p["ann_vol"] == pytest.approx(np.std(port.to_numpy(), ddof=1) * math.sqrt(252), rel=1e-9)
    dd = growth / np.maximum.accumulate(growth) - 1
    assert p["max_drawdown"] == pytest.approx(dd.min(), rel=1e-9)
    assert p["current_drawdown"] == pytest.approx(dd[-1], rel=1e-9)
    assert p["return_last_21d"] == pytest.approx(np.prod(1 + port.to_numpy()[-21:]) - 1, rel=1e-9)


def test_real_var_es_and_contributions_recomputed(real):
    res, px, port = real
    v = np.sort(port.to_numpy())
    for c in ("0.95", "0.99"):
        q = np.quantile(v, 1 - float(c))
        got = res["risk"]["all_days"][c]["historical"]
        assert got["var"] == pytest.approx(-q, rel=1e-9)
        assert got["es"] == pytest.approx(-v[v <= q].mean(), rel=1e-9)
    rets = px.pct_change().dropna()
    tail = rets[port <= np.quantile(port, 0.05)]
    contrib = -(tail.mean() * 0.25)
    for row in res["risk"]["es_contributions_95"]:
        assert row["es_contribution"] == pytest.approx(contrib[row["ticker"]], abs=1e-6)
        assert row["pct_of_es"] == pytest.approx(contrib[row["ticker"]] / contrib.sum(), abs=1e-6)


def test_real_backtest_exception_counts_recomputed(real):
    """Rebuild the three regime-independent forecasters from scratch and recount exceptions."""
    res, _, port = real
    bt = res["backtest"]
    window, lam = bt["window"], 0.94
    r = port.to_numpy()
    v = np.empty(len(r))
    v[0] = np.var(r[:20])
    for t in range(1, len(r)):
        v[t] = lam * v[t - 1] + (1 - lam) * r[t - 1] ** 2
    sig = np.sqrt(v)
    start = int(np.searchsorted(port.index, pd.Timestamp(bt["first_date"])))
    end = int(np.searchsorted(port.index, pd.Timestamp(bt["last_date"]))) + 1
    counts: dict[tuple[str, float], int] = {}
    for c in (0.95, 0.99):
        zq = stats.norm.ppf(1 - c)
        for m in ("historical", "parametric_normal", "ewma_normal"):
            n_exc = 0
            for t in range(start, end):
                h = r[t - window:t]
                if m == "historical":
                    var = -np.quantile(h, 1 - c)
                elif m == "parametric_normal":
                    var = -(h.mean() + zq * h.std(ddof=1))
                else:
                    var = -zq * sig[t]
                n_exc += int(-r[t] > var)
            counts[(m, c)] = n_exc
    summary = {(row["method"], row["confidence"]): row for row in bt["summary"]}
    for key, n_exc in counts.items():
        assert summary[key]["exceptions"] == n_exc, key
        assert summary[key]["n_obs"] == end - start


# =============================================================== 5. README claims
def _readme() -> str:
    return README.read_text(encoding="utf-8")


def _printed_matches(token: str, value: float, *, pct: bool) -> bool:
    """True when `token` (e.g. '−11.9%', '0.058', '<0.001') is a correct rounding of `value`."""
    t = token.replace("−", "-").replace("*", "").replace("+", "").replace(",", "").strip()
    if t.startswith("<"):
        return value < float(t[1:].rstrip("%")) / (100 if pct else 1)
    t = t.rstrip("%")
    decimals = len(t.split(".")[1]) if "." in t else 0
    shown = value * 100 if pct else value
    return abs(round(shown, decimals) - float(t)) < 10 ** (-decimals) / 2 + 1e-12


def _row(label: str) -> list[str]:
    for line in _readme().splitlines():
        cells = [c.strip() for c in line.strip().strip("|").split("|")]
        if line.startswith("|") and cells[0].replace("*", "") == label:
            return cells
    raise AssertionError(f"README row not found: {label}")


def test_readme_headline_numbers():
    res = _results()
    text = _readme().replace("−", "-")
    p, d, rg = res["portfolio"], res["data"], res["regimes"]
    expected = [
        f"{p['ann_return']:.1%} annualised return", f"{p['ann_vol']:.1%} volatility",
        f"{p['max_drawdown']:.1%} max drawdown", f"{d['trading_days']:,} trading days",
        f"since {rg['current_regime_since']}", f"{p['return_last_21d']:.2%} over the last 21 days",
        f"as of {d['last_date']}", f"**{rg['look_ahead_check']['label_disagreement_rate']:.1%}**",
        f"{res['backtest']['summary'][0]['n_obs']:,} days",
    ]
    for s in expected:
        assert s in text, s
    assert f"**{rg['current_regime']}**" in text
    all95 = res["risk"]["all_days"]["0.95"]["historical"]
    assert f"| 95% 1-day VaR / ES, all days | {all95['var']:.2%} / {all95['es']:.2%} |" in text
    for row in res["risk"]["es_contributions_95"]:
        share = f"{row['pct_of_es']:.0%}"
        if row["ticker"] in ("QQQ", "TLT"):
            assert re.search(rf"{row['ticker']} is 25% of capital but \**{share}\**", text), row
    for s in rg["silhouette_by_k"]:
        if s["k"] in (2, 3, 4):
            assert f"k = {s['k']}: {s['silhouette']:.2f}" in text, s


def test_readme_regime_table():
    res = _results()
    rg, by = res["regimes"], res["risk"]["by_regime"]
    prof = {r["regime"]: r for r in rg["profile"]}
    for label in rg["share_of_days"]:
        cells = _row(label)
        share, spell, ret, vol, var, es = cells[1:7]
        assert _printed_matches(share, rg["share_of_days"][label], pct=True), (label, share)
        assert _printed_matches(spell.replace(" days", ""), rg["mean_spell_days"][label], pct=False), label
        assert _printed_matches(ret, prof[label]["ann_return"], pct=True), (label, ret)
        assert _printed_matches(vol, prof[label]["ann_vol"], pct=True), (label, vol)
        assert _printed_matches(var, by[label]["0.95"]["var"], pct=True), (label, var)
        assert _printed_matches(es, by[label]["0.95"]["es"], pct=True), (label, es)


BACKTEST_LABELS = {
    "ewma_normal": "EWMA normal (RiskMetrics)", "filtered_historical": "Filtered historical simulation",
    "historical": "Historical (500-day)", "parametric_normal": "Parametric normal",
    "regime_conditional": "Regime-conditional historical",
}


def test_readme_backtest_table():
    res = _results()
    summary = {(r["method"], r["confidence"]): r for r in res["backtest"]["summary"]}
    s95 = next(iter(summary.values()))
    assert f"exp. {round(s95['n_obs'] * 0.05, 1):g}" in _readme()
    assert f"exp. {round(s95['n_obs'] * 0.01, 1):g}" in _readme()
    for method, label in BACKTEST_LABELS.items():
        cells = _row(label)
        a, b = summary[(method, 0.95)], summary[(method, 0.99)]
        assert int(cells[1].strip("*")) == a["exceptions"], label
        assert cells[2].strip("*").split(" ")[0] == a["verdict"], label
        assert int(cells[3].strip("*")) == b["exceptions"], label
        assert _printed_matches(cells[4], b["kupiec_p"], pct=False), (label, cells[4], b["kupiec_p"])
        assert _printed_matches(cells[5], b["christoffersen_p"], pct=False), (label, cells[5])
        assert cells[6].strip("*") == b["basel_zone"], label
    # "no model passes every test at 99%" and "volatility-adaptive models pass at 95%"
    assert all(summary[(m, 0.99)]["verdict"] == "reject" for m in BACKTEST_LABELS)
    assert {m for m in BACKTEST_LABELS if summary[(m, 0.95)]["verdict"] == "pass"} == \
        {"ewma_normal", "filtered_historical"}
