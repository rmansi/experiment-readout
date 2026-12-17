# experiment-readout

Statistics for reading out online A/B tests, validated on real data and applied to two public randomized
experiments: a 64,000-customer e-mail test and a 14-million-user ad campaign.

[![CI](https://github.com/rmansi/experiment-readout/actions/workflows/ci.yml/badge.svg)](https://github.com/rmansi/experiment-readout/actions/workflows/ci.yml)
[![Live demo](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](https://experiment-readout.streamlit.app/)

**Live demo:** [experiment-readout.streamlit.app](https://experiment-readout.streamlit.app/) (the app sleeps when unused, so the first visit can take a minute)

![The readout app: pick arms and metrics, get the validity check, the decision, lift with confidence intervals, segment effects, and a power calculator](docs/app-demo.gif)

## Findings

**[Hillstrom e-mail test](reports/hillstrom.md)** (3 arms, 64k customers). Both campaigns raise spend per customer
(men's e-mail +118%, women's +65%, both significant after Holm correction). The men's e-mail beats the women's
head to head (+$0.35 per customer, 95% CI +$0.03 to +$0.66), and among customers who previously bought only
women's items it lifts spend as much as the women's e-mail does. Recommendation: send the men's e-mail to everyone. The segment differences are not
statistically distinguishable (all Cochran's Q p > 0.15), so targeting would need its own test.

**[Criteo ad campaign](reports/criteo.md)** (13.98M users, 85/15 split). The readout's validity checks catch a
real problem in the public data: the sample ratio passes, but all 12 pre-treatment features are imbalanced
(up to 65 standard errors) and a classifier predicts assignment above chance (AUC 0.510, p < 1e-200), most
likely because the file pools several separate tests. The naive lift (+27% visits, +59% conversions) shrinks to
about +17% to +20% and +47% to +49% once features are adjusted for. The campaign works, but the size of the
effect needs the per-test IDs to pin down. The usual "|SMD| < 0.1" balance rule would have missed this.

**[Method validation](reports/validation.md)** on 2,000 real A/A splits of the Hillstrom control group:

![false positive rates](reports/figures/validation_false_positives.png)

Fixed-horizon tests hold their 5% false positive rate. Stopping at the first p < 0.05 over 20 looks gives
24.5% false positives; the mSPRT always-valid p-value gives 1.2%. Power at the planned MDE is 78.5%
(95% CI 76.6% to 80.2%) against a planned 80%.

## What's in the library (`src/expkit`)

| Need | Function | Where it is checked |
|---|---|---|
| Sample size and MDE, any split ratio | `sample_size_means`, `sample_size_proportions`, `mde_*` | tests vs statsmodels; real-data power check |
| Sample ratio mismatch | `srm_check` | tests; both case studies |
| Covariate balance beyond SMD rules, assignment predictability | `covariate_balance`, `assignment_auc` | tests; Criteo |
| Welch t, two-proportion z, relative lift with delta-method CI | `welch_ttest`, `proportion_ztest` | tests vs scipy/statsmodels; A/A |
| Ratio metrics where the analysis unit isn't the randomization unit | `ratio_metric_delta` | tests vs bootstrap; Hillstrom spend per visit |
| Heavy-tailed metrics | `bootstrap_diff` | Hillstrom spend |
| Variance reduction | `cuped`, `regression_adjusted` (Lin 2013, HC2), `cupac` (cross-fitted ML covariate) | tests incl. unbiasedness; both case studies |
| Post-stratification | `stratified_diff` | Simpson's paradox test; Criteo propensity strata |
| Continuous monitoring | `always_valid_pvalues` (mSPRT), `cumulative_looks` | A/A peeking simulation; Criteo |
| Several arms, metrics or segments | `holm`, `benjamini_hochberg`, `segment_effects` (with Cochran's Q) | tests vs statsmodels; Hillstrom segments |
| Pre-registered decision rule | `ExperimentConfig`, `run_readout`, `to_markdown` | tests for ship / hold / no-ship / invalid |

```python
from expkit import ExperimentConfig, run_readout, to_markdown

cfg = ExperimentConfig(
    arm_col="arm", control="control", treatments=["new_ranker"],
    primary="converted", secondary=["revenue"], guardrails={"latency_ms": "increase"},
    binary_metrics=["converted"], cuped_covariate="pre_period_revenue",
)
readout = run_readout(df, cfg)
print(readout.decisions)        # {'new_ranker': 'ship'}
print(to_markdown(readout))
```

## Readout app

[Try it live](https://experiment-readout.streamlit.app/), or run `streamlit run app/streamlit_app.py`. It opens a readout for an uploaded CSV (one row per randomization unit) or the
Hillstrom example: validity checks, the decision, lift chart, segment explorer, and a power calculator for
planning the next test.


## Reproduce

```bash
pip install -e ".[dev,analysis,app]"
python scripts/download_data.py          # Hillstrom (0.4 MB) + Criteo (~340 MB parquet)
pytest -q                                # 30 tests
python validation/run_validation.py      # ~10 s
cd analyses && python hillstrom_readout.py && python criteo_readout.py   # Criteo takes ~1 min on 4 cores
```

CI runs lint, the test suite on Python 3.10 and 3.12, and re-runs the real-data validation, failing if
`reports/validation.md` changes.

## Layout

```
src/expkit/        library
tests/             unit and simulation tests
validation/        real-data A/A, peeking and power checks
analyses/          case-study scripts that write reports/*.md and figures
reports/           generated readouts
app/               Streamlit readout app
```

## Data

- Hillstrom, K. (2008). MineThatData E-Mail Analytics and Data Mining Challenge.
- Diemert, E., Betlei, A., Renaudin, C., Amini, M.-R. (2018). A Large Scale Benchmark for Uplift Modeling.
  AdKDD. Criteo uplift dataset v2.1, via Hugging Face `criteo/criteo-uplift`.

## References

Deng et al. (2013), CUPED. Lin (2013), regression adjustment in randomized experiments. Johari et al. (2017),
always-valid inference / mSPRT. Li, Tang and Bauman (2020, DoorDash), CUPAC. Fabijan et al. (2019), sample ratio mismatch.
