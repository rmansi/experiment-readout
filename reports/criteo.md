# Criteo ad campaign experiment: readout at 14M users

**Question.** Does the ad campaign cause more site visits and conversions, by how much, and how big is the effect on users who actually saw an ad?

**Data.** 13,979,592 users randomized 85/15 into the campaign or a hold-out. Outcomes: visit and conversion. Features f0 to f11 are anonymized pre-treatment user features. Source: Criteo AI Lab, *A Large Scale Benchmark for Uplift Modeling* (AdKDD 2018), dataset v2.1.

## Summary

- **The data fails a randomization check, and the readout catches it.** The sample ratio matches the design, but all 12 pre-treatment features are imbalanced between arms and a classifier predicts assignment (AUC 0.510, p = 1e-221). The likely cause is that the public file pools several separate tests with different treatment shares.
- **The campaign does increase visits and conversions,** under every estimator. The naive lift (+27.1% visits, +59.4% conversions) overstates it: adjusting for the features gives +20.4% and +49.0%.
- **Decision:** treat the effect as positive but its size as unconfirmed, and get the per-test IDs to stratify properly before using these numbers for budget decisions.
- **Per exposed user:** only 3.6% of treated users saw an ad, so the effect of an impression is about 28x the ITT effect.
- **Methods shown at scale:** unequal-split power, balance testing beyond the |SMD| < 0.1 rule, propensity stratification, cross-fitted CUPAC, compliance-adjusted effects and always-valid sequential p-values, on 14M rows in about a minute on 4 CPU cores.

## 1. Design: what an 85/15 split costs

| metric | control rate | MDE at 85/15 | MDE if split 50/50 |
|---|---|---|---|
| visit | 3.8201% | 1.05% relative | 0.75% relative |
| conversion | 0.1938% | 4.76% relative | 3.40% relative |

A small hold-out keeps more users in the campaign, but the variance of the estimate grows with 1/n_control + 1/n_treatment. Here the 85/15 split needs 1.96x the traffic of a 50/50 split for the same MDE.

## 2. Validity: the sample ratio passes, covariate balance does not

- **Sample ratio:** 2,096,937 control / 11,882,655 treatment vs 15/85 expected, p = 0.999. No mismatch, but the published file was subsampled to the documented ratio, so this passes by construction.
- **No exposure in control:** 0 control users saw an ad.
- **Covariate balance fails.** 12 of 12 pre-treatment features differ between arms after Bonferroni correction. The largest standardized difference is 0.049: that passes the common |SMD| < 0.1 rule of thumb, but chance alone would give about 0.0007 at this size, so it is about 65 standard errors out.
- **Assignment is predictable.** A gradient-boosted classifier predicts treatment from the features with a held-out AUC of 0.5097 (p = 1e-221 against 0.5). Under clean randomization it would be 0.5.

| feature | SMD (treatment - control) | Bonferroni p |
|---|---|---|
| f3 | -0.0488 | 0 |
| f6 | -0.0404 | 0 |
| f5 | -0.0306 | 0 |
| f9 | +0.0240 | 5e-230 |
| f1 | +0.0240 | 1e-247 |
| f8 | -0.0224 | 2e-199 |
| f7 | +0.0213 | 2e-181 |
| f10 | +0.0106 | 7e-45 |
| f4 | +0.0080 | 1e-25 |
| f0 | -0.0069 | 6e-19 |
| f2 | -0.0062 | 1e-15 |
| f11 | -0.0052 | 5e-11 |

**Why.** Criteo's documentation says the dataset was *assembled from several incrementality tests*. Each test is randomized, but if tests differ in their treatment share and their baseline visit rate, pooling them makes assignment correlated with the user features (which carry the test's population) and with the outcome: a Simpson's paradox setup. The test ID is not released, so it can't be stratified on directly.

## 3. Effect of the campaign: naive vs adjusted

If assignment depends on features, comparing means is biased; conditioning on the features removes the part of that bias the features capture. Three adjusted estimators, all cross-fitted so no user is scored by a model trained on them:

- **Propensity strata:** predict P(treatment | features), cut into 20 equal-size strata, and average the within-stratum differences.
- **CUPAC** (Li, Tang and Bauman, DoorDash 2020): predict the outcome from features and use it as the CUPED covariate. Linear and gradient-boosted versions.

| metric | method | absolute lift | 95% CI | relative lift | std. error |
|---|---|---|---|---|---|
| visit | unadjusted | +0.01034 | +0.01006 to +0.01063 | +27.1% | 0.000146 |
| visit | propensity strata (20) | +0.00780 | +0.00751 to +0.00808 | +20.4% | 0.000147 |
| visit | CUPAC, linear | +0.00700 | +0.00675 to +0.00724 | +18.3% | 0.000127 |
| visit | CUPAC, gradient boosting | +0.00640 | +0.00616 to +0.00664 | +16.7% | 0.000122 |
| conversion | unadjusted | +0.00115 | +0.00108 to +0.00122 | +59.4% | 0.000034 |
| conversion | propensity strata (20) | +0.00095 | +0.00088 to +0.00102 | +49.0% | 0.000036 |
| conversion | CUPAC, linear | +0.00092 | +0.00085 to +0.00098 | +47.3% | 0.000032 |
| conversion | CUPAC, gradient boosting | +0.00093 | +0.00087 to +0.00099 | +48.0% | 0.000032 |

Every method agrees the campaign increases visits and conversions. They disagree on how much: once features are accounted for, the visit lift shrinks by about a third and the conversion lift by about a fifth, far outside the naive confidence interval. In a cleanly randomized test, adjustment narrows the interval but leaves the estimate where it was (compare the Hillstrom readout, where it moves by under 1%). The adjusted numbers are the better estimate here, but they only remove imbalance the 12 features capture, so the honest readout is a **direction, not a size**: the effect is positive, roughly in the adjusted range, and pinning it down needs the test IDs for a properly stratified analysis.

![naive vs adjusted](figures/criteo_adjustment.png)

## 4. Effect per exposed user

Only 3.6% of users assigned to the campaign were shown an ad (auctions are lost, users leave). The lift above is the intent-to-treat (ITT) effect: *what running the campaign does*. Dividing by the exposure rate (the Wald estimator of the complier average causal effect) gives *what an impression does for users who get one*, assuming assignment only acts through exposure. The control arm had no exposure, so there are no always-takers.

| metric | estimate used | ITT (absolute) | effect on exposed (absolute) | 95% CI |
|---|---|---|---|---|
| visit | unadjusted | +1.0342% | +28.70% | +27.90% to +29.50% |
| visit | propensity strata | +0.7795% | +21.63% | +20.83% to +22.43% |
| conversion | unadjusted | +0.1152% | +3.20% | +3.01% to +3.38% |
| conversion | propensity strata | +0.0949% | +2.63% | +2.44% to +2.83% |

## 5. Continuous monitoring: when could we have stopped?

The data has no timestamps, so arrival order is simulated by shuffling users within each arm, and the conversion rate is checked at 50 looks, spaced geometrically from 0.01% to 100% of users. The mixture SPRT (mSPRT, Johari et al. 2017) with a N(0, 0.001^2) mixing distribution gives p-values that stay valid however often they are checked (validated on real A/A splits in [validation.md](validation.md): 1.2% false positives over 20 looks, against 24.5% for stopping at the first fixed-horizon p < 0.05). This section shows the monitoring method on the unadjusted conversion metric; the imbalance in section 2 applies to it as well.

The always-valid p-value crosses 0.05 at look 15 of 50, after 19,423 users (0.14% of the full sample). The fixed-horizon p-value first dips under 0.05 at 1,397 users, with 5 conversions in total, then rises back above it: stopping there is exactly the peeking error the validation measured. The always-valid p-value waits for enough evidence, and once it crosses it never needs to be taken back.

![sequential monitoring](figures/criteo_sequential.png)

