# Hillstrom e-mail experiment: readout

**Question.** Should we e-mail customers, and if so which campaign and to whom?

**Data.** 64,000 customers who purchased in the last 12 months, randomized to three arms (men's e-mail, women's e-mail, no e-mail) and followed for two weeks. Outcomes: site visit, purchase (conversion), and spend in dollars. Source: Kevin Hillstrom, MineThatData E-Mail Analytics Challenge (2008).

**Pre-registered plan.** Primary metric: spend per customer (revenue is the business goal). Secondary: visit and conversion rates. Both campaigns are compared with no e-mail, with Holm correction across the two comparisons, then with each other. alpha = 0.05.

## Summary

- **The experiment is valid.** Arm sizes match the 1:1:1 design (SRM p = 0.90).
- **Both e-mails pay off.** Spend per customer rose +118% with the men's e-mail (95% CI +54% to +181%) and +65% with the women's (+15% to +115%), significant after Holm correction. Visits and purchases rose too.
- **The men's e-mail wins head to head**: +$0.35 spend per customer (95% CI +$0.03 to +$0.66), and more visits and purchases.
- **Recommendation: send the men's e-mail to all customers.** The women's e-mail only shows a clear lift for customers who previously bought only women's items, and the men's e-mail lifts that group just as much. Effects do not differ significantly across segments (all Cochran's Q p > 0.15), so segment targeting would need a follow-up test to justify it.
- **Methods notes.** The bootstrap confirms the t-based intervals on heavy-tailed spend. The delta method shows the extra visits are not lower-value visits. Covariate adjustment cuts variance by under 3% here, because 12-month purchase history barely predicts two-week behavior.

## 1. Design check: minimum detectable effects

With about 21,300 customers per arm, 80% power and a two-sided alpha of 0.05:

| metric | control baseline | MDE (absolute) | MDE (relative) |
|---|---|---|---|
| visit | 0.1062 | 0.0084 | 7.9% |
| conversion | 0.0057 | 0.0020 | 35.8% |
| spend | 0.6528 | 0.3145 | 48.2% |

Conversion is rare (0.57%), so only effects of roughly +30% or more were detectable. Spend is heavy-tailed (99% zeros), so its MDE is large too. Visit is the most sensitive metric.

## 2. Validity and results vs no e-mail

### Validity

Sample ratio check: observed [21306, 21307, 21387], expected [21333, 21333, 21333], chi2 = 0.20, p = 0.904 -> no mismatch

### Results

| treatment | metric | role | method | control_mean | treatment_mean | rel_diff | rel_ci_low | rel_ci_high | p_value |
|---|---|---|---|---|---|---|---|---|---|
| Mens E-Mail | spend | primary | welch_t | 0.6528 | 1.4226 | +117.93% | +54.43% | +181.43% | 1.2e-07 |
| Mens E-Mail | spend | primary | regression_adjusted | 0.6528 | 1.4226 | +117.48% | +54.15% | +180.81% | 1.2e-07 |
| Mens E-Mail | visit | secondary | two_prop_z | 0.1062 | 0.1828 | +72.14% | +63.84% | +80.44% | 5.7e-112 |
| Mens E-Mail | visit | secondary | regression_adjusted | 0.1062 | 0.1828 | +71.64% | +63.48% | +79.80% | 4.4e-115 |
| Mens E-Mail | conversion | secondary | two_prop_z | 0.0057 | 0.0125 | +118.84% | +72.15% | +165.53% | 1.5e-13 |
| Mens E-Mail | conversion | secondary | regression_adjusted | 0.0057 | 0.0125 | +118.29% | +71.75% | +164.84% | 1.8e-13 |
| Womens E-Mail | spend | primary | welch_t | 0.6528 | 1.0772 | +65.02% | +14.91% | +115.12% | 0.0011 |
| Womens E-Mail | spend | primary | regression_adjusted | 0.6528 | 1.0772 | +65.05% | +14.99% | +115.12% | 0.0011 |
| Womens E-Mail | visit | secondary | two_prop_z | 0.1062 | 0.1514 | +42.61% | +35.44% | +49.77% | 3.2e-44 |
| Womens E-Mail | visit | secondary | regression_adjusted | 0.1062 | 0.1514 | +42.77% | +35.70% | +49.84% | 4.9e-46 |
| Womens E-Mail | conversion | secondary | two_prop_z | 0.0057 | 0.0088 | +54.33% | +19.32% | +89.34% | 0.00016 |
| Womens E-Mail | conversion | secondary | regression_adjusted | 0.0057 | 0.0088 | +54.36% | +19.38% | +89.33% | 0.00015 |

### Decision

- **Mens E-Mail** vs No E-Mail: `ship`
- **Womens E-Mail** vs No E-Mail: `ship`

`regression_adjusted` is the Lin (2013) estimator with all seven pre-treatment covariates. It barely moves the standard errors here (see section 5).

![lift by arm](figures/hillstrom_lift.png)

## 3. Which e-mail? Men's vs women's head to head

| metric | women's | men's | men's minus women's | 95% CI | p (Holm, 3 metrics) |
|---|---|---|---|---|---|
| spend | 1.0772 | 1.4226 | +0.3454 | +0.0326 to +0.6583 | 0.03 |
| visit | 0.1514 | 0.1828 | +0.0314 | +0.0243 to +0.0384 | 1.1e-17 |
| conversion | 0.0088 | 0.0125 | +0.0037 | +0.0017 to +0.0056 | 0.00041 |

## 4. Robustness checks on spend

Spend is 99% zeros with a long right tail, so the normal-approximation CI is checked against a 5,000-draw bootstrap:

| comparison | Welch 95% CI | bootstrap 95% CI |
|---|---|---|
| Mens E-Mail vs none | +0.485 to +1.055 | +0.480 to +1.057 |
| Womens E-Mail vs none | +0.169 to +0.680 | +0.173 to +0.687 |

They agree to within a few cents, so the t-based inference is fine at this sample size.

**Visit quality.** More visits could just mean more low-intent clicks. Spend per visit is a ratio metric whose unit (a visit) is not the randomization unit (a customer), so its variance comes from the delta method:

| comparison | spend per visit, control | spend per visit, e-mail | relative change | 95% CI | p |
|---|---|---|---|---|---|
| Mens E-Mail vs none | $6.15 | $7.78 | +26.6% | -9.8% to +63.0% | 0.098 |
| Womens E-Mail vs none | $6.15 | $7.11 | +15.7% | -18.9% to +50.4% | 0.33 |

Spend per visit is not lower in either e-mail arm, so the extra visits are not lower-value visits (the confidence intervals are wide, so a moderate drop can't be ruled out).

## 5. Variance reduction: why CUPED doesn't help here

| treatment | metric | variance reduction from regression adjustment |
|---|---|---|
| Mens E-Mail | spend | 0.2% |
| Mens E-Mail | visit | 2.9% |
| Mens E-Mail | conversion | 0.3% |
| Womens E-Mail | spend | 0.2% |
| Womens E-Mail | visit | 2.8% |
| Womens E-Mail | conversion | 0.2% |

CUPED's variance reduction is about the squared correlation between the covariate and the outcome. Correlations with the outcomes are tiny:

|         |   visit |   conversion |   spend |
|:--------|--------:|-------------:|--------:|
| history |   0.065 |        0.029 |   0.022 |
| recency |  -0.075 |       -0.024 |  -0.016 |

Pre-period spend (`history`) is a 12-month total while the outcome is a two-week window, so it explains under 1% of the variance. CUPED pays off when the pre-period metric is the same metric over a comparable window (see the Criteo readout, where it does).

## 6. Who responds? Effects by segment

Segment cuts are exploratory: p-values are Benjamini-Hochberg adjusted within each table, and Cochran's Q tests whether effects actually differ across segments.

**Mens E-Mail, spend, by past purchase category** (Cochran's Q p = 0.23, I^2 = 32%)

| segment | n_control | n_treatment | abs_diff | ci_low | ci_high | rel_diff | p_value | q_value |
|---|---|---|---|---|---|---|---|---|
| both | 2149 | 2181 | 1.8250 | 0.4902 | 3.1598 | +154.6% | 0.0074 | 0.0074 |
| mens only | 9638 | 9558 | 0.6827 | 0.2472 | 1.1183 | +98.2% | 0.0021 | 0.0032 |
| womens only | 9519 | 9568 | 0.6157 | 0.2697 | 0.9618 | +125.5% | 0.0005 | 0.0015 |

**Womens E-Mail, spend, by past purchase category** (Cochran's Q p = 0.34, I^2 = 7%)

| segment | n_control | n_treatment | abs_diff | ci_low | ci_high | rel_diff | p_value | q_value |
|---|---|---|---|---|---|---|---|---|
| both | 2149 | 2118 | 0.1619 | -0.8133 | 1.1371 | +13.7% | 0.7449 | 0.7449 |
| mens only | 9638 | 9622 | 0.2784 | -0.1236 | 0.6803 | +40.0% | 0.1747 | 0.2620 |
| womens only | 9519 | 9647 | 0.6316 | 0.2951 | 0.9682 | +128.8% | 0.0002 | 0.0007 |

![segment effects](figures/hillstrom_segments.png)

**Mens E-Mail, spend, by channel** (Cochran's Q p = 0.33)

| segment | n_control | n_treatment | abs_diff | ci_low | ci_high | rel_diff | p_value | q_value |
|---|---|---|---|---|---|---|---|---|
| Multichannel | 2606 | 2577 | 1.2091 | 0.3911 | 2.0272 | +196.4% | 0.0038 | 0.0057 |
| Phone | 9327 | 9240 | 0.5641 | 0.1612 | 0.9670 | +87.5% | 0.0061 | 0.0061 |
| Web | 9373 | 9490 | 0.8504 | 0.3972 | 1.3037 | +126.7% | 0.0002 | 0.0007 |

**Mens E-Mail, spend, by customer_type** (Cochran's Q p = 0.19)

| segment | n_control | n_treatment | abs_diff | ci_low | ci_high | rel_diff | p_value | q_value |
|---|---|---|---|---|---|---|---|---|
| new (first purchase < 12 mo) | 10695 | 10686 | 0.9600 | 0.5938 | 1.3262 | +257.8% | 0.0000 | 0.0000 |
| returning | 10611 | 10621 | 0.5780 | 0.1416 | 1.0143 | +61.8% | 0.0094 | 0.0094 |

