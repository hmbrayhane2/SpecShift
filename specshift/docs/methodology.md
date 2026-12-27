# Methodology

## Estimator

OLS through `statsmodels`, with an intercept by default in every specification. Tests and
intervals use the t distribution with n − k degrees of freedom, including with HC
covariance estimators. Without an intercept, R² is the uncentred version.

## Sample construction

Applied in this order, each exclusion counted and reported:

1. Sample period, inclusive at both ends. A period variant *replaces* the baseline period.
2. Inclusion rules. A variant rule is added to the baseline `sample_query`. A rule that
   evaluates to missing excludes the row.
3. Missing values in model variables: raise (default), or complete cases per specification.
4. Outliers: with z = (v − mean(v)) / sd(v), sd using n − 1, computed once (not iteratively)
   on the sample after steps 1–3, exclude a row if |z| > threshold for **any** screened
   column. Default columns are the outcome and the target.

## Comparable estimand

Each specification reports the sample-average marginal effect of the target x on the outcome:

    effect = (1/n) Σ ∂ŷ_i/∂x_i = c'b

| Form | Regressor(s) | Derivative |
|---|---|---|
| linear | x | b |
| log (x > 0) | ln x | b / x |
| sqrt (x > 0) | √x | b / (2√x) |
| asinh | asinh x | b / √(1 + x²) |
| quadratic | x, (x − x̄)² | b1 + 2·b2·(x − x̄) |

The squared term is centred at the estimation sample's mean. Fitted values and the average
marginal effect are the same as with x², but the arithmetic is stable when x is far from
zero; b1 is then the slope at the mean.

The standard error is √(c'Vc), treating observed x as fixed. An average can hide effects
that differ in sign across x; the report gives the observation-level range.

## Metrics

With β0 the baseline effect and β1 the variant effect:

- delta = β1 − β0; absolute difference = |delta|
- percentage_change = 100 · delta / |β0|, undefined (NaN) if |β0| ≤ `zero_tolerance` (1e-8).
  The tolerance is absolute, so adjust it to the scale of your variables.
- delta_in_baseline_se = delta / SE0
- sign reversal: sign(β0) · sign(β1) < 0
- significance: p < `alpha`; reported as lost, gained or unchanged
- interval overlap: the two intervals intersect (not an equality test)
- se_change = SE1 − SE0; r_squared_change = R²1 − R²0. R² is not comparable across samples.

## Sample versus specification

When a control or functional-form change also changes the rows, both specifications are
refitted on the common rows C:

    delta_same_sample = β1(C) − β0(C)
    delta_from_sample = delta − delta_same_sample

For period, inclusion and outlier variants the specification is unchanged, so the whole
delta is from the sample. The split is one accounting choice, not a unique decomposition.

## Ranking

Within each category, take the successful variant with the largest |delta|; sort categories
by it. The median and the number of alternatives are also reported.

## Classification

First matching rule wins; all flags are reported regardless of the label.

1. **Sign-sensitive**: any sign reversal (even if the reversed estimate is insignificant).
2. **Highly sensitive**: any |delta| / |β0| > `magnitude_threshold` (default 0.5).
3. **Directionally stable**: any significance change.
4. **Stable**: otherwise. This includes a result that is consistently *insignificant*; the
   explanation says so.
- **Not assessed**: no variant could be estimated.

The defaults are conventions, not statistical tests. Failed specifications are not covered
by the label and are named in the explanation.

## Failures

Too few observations, a constant outcome or target, a rank-deficient design, a design that
is numerically unreliable (rank lost through magnitude differences, or a column-scaled
condition number above 1e10), an exact fit, HC2 or HC3 with a leverage-one row, an invalid
domain for a transformation, or a non-finite standard error mark a variant as `failed`.
The same problem in the baseline raises `RegressionError`. Invalid column names and
configurations always raise.
