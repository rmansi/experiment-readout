from pathlib import Path

import numpy as np
import pandas as pd
import pytest

st_testing = pytest.importorskip("streamlit.testing.v1")
APP = str(Path(__file__).resolve().parents[1] / "app" / "streamlit_app.py")


def test_app_runs_on_synthetic_example(monkeypatch):
    rng = np.random.default_rng(0)
    n = 6000
    df = pd.DataFrame(
        {
            "segment": rng.choice(["No E-Mail", "Mens E-Mail", "Womens E-Mail"], n),
            "history": rng.gamma(2, 100, n),
            "visit": rng.integers(0, 2, n),
            "conversion": rng.integers(0, 2, n),
            "spend": rng.gamma(1, 5, n),
            "channel": rng.choice(["Web", "Phone"], n),
        }
    )
    import expkit  # noqa: F401  (make sure the package imports before the app)

    at = st_testing.AppTest.from_file(APP, default_timeout=60)

    class _Fake:
        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

        def read(self):
            return b""

    monkeypatch.setattr("urllib.request.urlopen", lambda *a, **k: _Fake())
    monkeypatch.setattr("pandas.read_csv", lambda *a, **k: df)
    at.run()
    assert not at.exception
    assert any("vs No E-Mail" in m.value for m in at.markdown)
