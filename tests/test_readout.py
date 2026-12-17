import numpy as np
import pandas as pd

from expkit import ExperimentConfig, run_readout, segment_effects, to_markdown


def _df(rng, n=30_000, lift=0.02, split=(0.5, 0.5)):
    arm = rng.choice(["control", "new"], n, p=split)
    pre = rng.gamma(2, 50, n)
    conv = rng.random(n) < 0.10 + lift * (arm == "new")
    revenue = conv * (pre * 0.3 + rng.gamma(2, 20, n))
    latency = rng.normal(200, 20, n)
    seg = rng.choice(["a", "b", "c"], n)
    return pd.DataFrame(
        {"arm": arm, "pre": pre, "converted": conv.astype(int), "revenue": revenue, "latency": latency, "seg": seg}
    )


def _cfg(**kw):
    base = dict(
        arm_col="arm",
        control="control",
        treatments=["new"],
        primary="converted",
        secondary=["revenue"],
        guardrails={"latency": "increase"},
        binary_metrics=["converted"],
        cuped_covariate="pre",
    )
    base.update(kw)
    return ExperimentConfig(**base)


def test_ship_when_primary_wins():
    r = run_readout(_df(np.random.default_rng(0)), _cfg())
    assert r.decisions["new"] == "ship"
    assert "## Decision" in to_markdown(r)


def test_inconclusive_when_no_effect():
    r = run_readout(_df(np.random.default_rng(1), lift=0.0), _cfg())
    assert r.decisions["new"] == "inconclusive"


def test_srm_invalidates():
    r = run_readout(_df(np.random.default_rng(2), split=(0.53, 0.47)), _cfg())
    assert r.srm.mismatch
    assert r.decisions["new"] == "invalid"


def test_guardrail_holds_launch():
    df = _df(np.random.default_rng(3))
    df.loc[df.arm == "new", "latency"] += 5
    assert run_readout(df, _cfg()).decisions["new"] == "hold"


def test_segment_effects_and_heterogeneity():
    rng = np.random.default_rng(4)
    df = _df(rng, n=60_000, lift=0.0)
    boost = (df.arm == "new") & (df.seg == "a")
    df.loc[boost, "converted"] = (rng.random(boost.sum()) < 0.16).astype(int)
    out, het = segment_effects(df, "seg", "converted", "arm", "control", "new")
    assert set(out["segment"]) == {"a", "b", "c"}
    assert out.set_index("segment").loc["a", "significant_fdr"]
    assert het["p_value"] < 0.01
