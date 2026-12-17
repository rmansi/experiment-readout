# Method validation

Real-data checks on the 21,306 customers in the Hillstrom control arm, 2,000 random splits each. Produced by `validation/run_validation.py`.

| check | metric | observed | 95% CI | target |
|---|---|---|---|---|
| A/A, fixed horizon | visit | 5.0% | 4.1% to 6.0% | 5% |
| A/A, fixed horizon | conversion | 5.1% | 4.3% to 6.2% | 5% |
| A/A, fixed horizon | spend | 4.0% | 3.3% to 5.0% | 5% |
| A/A, fixed horizon | spend (CUPED) | 4.2% | 3.4% to 5.1% | 5% |
| A/A, stop at first p<0.05 over 20 looks | visit | 24.5% | 22.7% to 26.4% | 5% |
| A/A, mSPRT always-valid p over 20 looks | visit | 1.2% | 0.8% to 1.8% | 5% |
| Power at planned MDE (+0.0118 abs visit rate) | visit | 78.5% | 76.6% to 80.2% | 80% |

CUPED with pre-period spend (`history`) cut the variance of the spend estimate by 0.0% on average (theta estimated on the pooled sample).

![false positive rates](figures/validation_false_positives.png)
