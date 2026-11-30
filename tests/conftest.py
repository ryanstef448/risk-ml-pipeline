import pytest

from riskpipe.config import load_config
from riskpipe.ingest import simulate_prices


def _offline_config(root):
    return load_config(**{
        "data.source": "synthetic",
        "data.start": "2015-01-01",
        "data.end": "2021-12-31",
        "storage.db_path": str(root / "test.db"),
        "reporting.reports_dir": str(root / "reports"),
        "reporting.img_dir": str(root / "img"),
        "llm.provider": "mock",
        "llm.rag.index_path": str(root / "rag_index.npz"),
        "risk.monte_carlo_sims": 5000,
    })


@pytest.fixture(scope="session")
def cfg(tmp_path_factory):
    """Offline config shared by the session: synthetic data, temp storage, mock LLM."""
    return _offline_config(tmp_path_factory.mktemp("riskpipe"))


@pytest.fixture
def fresh_cfg(tmp_path):
    """Isolated config for tests that need an empty database."""
    return _offline_config(tmp_path)


@pytest.fixture(scope="session")
def synthetic():
    prices, true_regimes = simulate_prices(["SPY", "QQQ", "TLT", "GLD"], "2015-01-01", "2021-12-31",
                                           seed=3, return_regimes=True)
    return prices, true_regimes


@pytest.fixture(scope="session")
def pipeline_results(cfg):
    from riskpipe.pipeline import run_pipeline

    return run_pipeline(cfg)
