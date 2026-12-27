# SpecShift

Audit how much an OLS estimate depends on individual analytical choices, changing **one
decision at a time** against a declared baseline.

Distribution name: `specshift-audit`. Import name: `specshift`. (The name `specshift` on PyPI
belongs to an unrelated API-contract tool; do not install both in one environment.)

## The research problem

*How much does an empirical conclusion depend on the researcher's analytical choices?*
Controls, sample periods, outlier rules, functional forms and standard-error estimators are
often each defensible in more than one way. Reporting one specification hides how the
estimate would have moved under the others.

## Features

- Baseline OLS with statsmodels, with coefficients, intervals, fit and residual diagnostics.
- One-at-a-time variants: add or remove a control, sample period, sample inclusion rule,
  z-score outlier exclusion, target transformation (log, sqrt, asinh, quadratic), and
  nonrobust or HC0–HC3 standard errors.
- Transformations are compared as average marginal effects, so units match the baseline.
- Change in estimate, percentage change, sign reversal, significance change, interval
  overlap, standard-error and R² change.
- With missing data, the change on a common sample is separated from the change due to rows.
- Ranking by decision category, a rule-based stability label with its flags, four figures,
  a self-contained HTML report with an audit trail.
- Failed specifications are kept, warned about and listed; they are never silently dropped.
  Exact fits, unreliable designs and undefined HC2/HC3 errors count as failures.

![95% confidence intervals by specification for the synthetic example](docs/images/intervals.png)

## Installation

Not yet published to PyPI. Python 3.10 or newer, from a clone of this repository:

```bash
python -m pip install .
```

Using a virtual environment is recommended: `python -m venv .venv`, then
`source .venv/bin/activate` (Windows PowerShell: `.venv\Scripts\Activate.ps1`).

## Quick start

```python
from specshift import SpecificationAudit, make_growth_data

df = make_growth_data()  # SYNTHETIC data
audit = SpecificationAudit(
    data=df, outcome="GDP_growth", target="Investment",
    controls=["Inflation", "Interest_rate"],
)
results = audit.run(variations={
    "add_control": ["Government_spending"],
    "remove_control": ["Interest_rate"],
    "sample_period": [(1980, 1999), (2000, 2019)],
    "outlier_threshold": 3,
    "functional_form": ["log", "quadratic"],
    "cov_type": "HC1",
})

print(results.summary())          # one row per specification
print(results.comparisons())      # variant-versus-baseline metrics
print(results.sensitivity())      # ranking by decision category
print(results.classification())   # label and flags
figure = results.plot("intervals")  # coefficients | changes | intervals | ranking
results.report("specshift_report.html", data_note="Synthetic data.")
```

Other options: `sample_period`, `sample_query`, `time_column`, `cov_type`, `add_intercept`,
`missing="drop"`, `outlier_columns`, `alpha`, `magnitude_threshold`, `zero_tolerance`.
Inclusion rules are `{"sample_filter": {"label": "Inflation < 8"}}`. Queries are evaluated by
`pandas.DataFrame.eval`: never pass query strings from an untrusted source.

## Example output

From `python examples/growth_regression.py`. **The data are synthetic**, not findings about
any economy.

```text
SYNTHETIC DATA - not evidence about any real economy

spec_id                  description  n_obs  effect  std_error  p_value
    S00                     Baseline    800  0.2432     0.0126   0.0000
    S01      Add Government_spending    800  0.2020     0.0141   0.0000
    S02         Remove Interest_rate    800  0.2419     0.0126   0.0000
    S03          Period 1980 to 1999    400  0.3577     0.0158   0.0000
    S04          Period 2000 to 2019    400  0.1116     0.0176   0.0000
    S05              Exclude |z| > 3    790  0.2022     0.0131   0.0000
    S06       log form of Investment    800  0.2365     0.0130   0.0000
    S07 quadratic form of Investment    800  0.2259     0.0127   0.0000
    S08          HC1 standard errors    800  0.2432     0.0181   0.0000

 rank          category  effect   delta  n_tested
    1     Sample period  0.1116 -0.1316         2
    2     Added control  0.2020 -0.0412         1
    3 Outlier treatment  0.2022 -0.0410         1
    4   Functional form  0.2259 -0.0173         2
    5   Removed control  0.2419 -0.0013         1
    6   Standard errors  0.2432  0.0000         1

Highly sensitive: The estimate differs from baseline by more than 50% in S04.

Report written to specshift_output/specshift_report.html
```

The generating slope of growth on investment is 0.25 before 2000 and **zero** afterwards.
The post-2000 estimate (S04) is nevertheless clearly positive, because that variant still
omits government spending and keeps the boom observations. One-at-a-time comparisons show
which single changes matter; they do not show what several changes would do jointly, and no
specification is certified as correct. In a separate check outside the audit, restricting to
2000–2019, adding government spending **and** excluding |z| > 3 together gave 0.027
(p = 0.16), consistent with the true zero.

## Reading the outputs

| Output | What it answers |
|---|---|
| `summary()` | What was estimated, on how many rows, and what was excluded |
| `comparisons()` | How each single change differs from the baseline |
| `sensitivity()` | Which decision category moved the estimate most, among those tested |
| `classification()` | The label, plus every specification behind each flag |
| `plot(kind)` / `save_plots(dir)` | `coefficients`, `changes`, `intervals`, `ranking` |
| `report(path)` | All of the above, diagnostics, limitations and the audit trail in one HTML file |

## Methodology

The ranking is a **descriptive attribution**: it records how far the estimate moved when one
named decision changed. It is not a causal decomposition of the estimate, and the changes do
not add up to a total.

See [docs/methodology.md](docs/methodology.md). In short,
`delta = effect_variant - effect_baseline`,
`percentage_change = 100 * delta / |effect_baseline|`, and the label is the first that
applies: Sign-sensitive, Highly sensitive (change above 50% by default), Directionally
stable, Stable.

## Limitations

- Estimates are conditional associations. Nothing here establishes causality.
- Results depend on the baseline and on which alternatives you list. No interactions between
  decisions are examined, and the ranking is not a causal or variance decomposition.
- A category with more alternatives has more chances to show a large change.
- Trimming outliers on the outcome selects on the dependent variable and can bias estimates.
- Only the target can be transformed, not the outcome or controls. The baseline is linear.
- No fixed-effects interface, clustered or HAC errors, weights, instruments, non-OLS models
  or categorical encoding.
- No joint inference across specifications and no multiple-testing correction.
- Small samples are estimated whenever there is at least one residual degree of freedom.
  Check `n_obs` before reading a label: a tiny subsample can drive it.
- Interval overlap is not a test of equality. A change in significance is not itself a
  significant difference.

## Related tools and prior art

Specification sensitivity analysis is well established, and SpecShift does not introduce a
new statistical method.

| Work | What it provides |
|---|---|
| Extreme bounds analysis (Leamer) | Bounds on a coefficient across control sets |
| Multiverse analysis (Steegen et al.) | Analysis across all reasonable data-processing choices |
| Specification curve analysis (Simonsohn et al.) | Estimate curves and joint inference |
| Multimodel analysis (Young and Holsteen) | Model distributions and the influence of individual modeling choices |
| Vibration of effects (Patel et al.) | Variation in estimates across adjustment sets |
| [RobustiPy](https://github.com/RobustiPy/robustipy) (Python) | Large model spaces, bootstrap, joint inference, model selection |
| [specification_curve](https://github.com/aeturrell/specification_curve) (Python) | Specification curves over many choices and estimators |
| [specr](https://github.com/masurp/specr) (R) | Specification curve analysis and inference |
| [multiverse](https://github.com/MUCollective/multiverse) (R) | Declaring and running multiverse analyses |
| [Boba](https://github.com/uwdata/boba) | Authoring and visualizing multiverse analyses |

### References

- Gelman, A., & Stern, H. (2006). The difference between "significant" and "not significant"
  is not itself statistically significant. *The American Statistician*, 60(4), 328–331.
- Leamer, E. E. (1983). Let's take the con out of econometrics. *American Economic Review*,
  73(1), 31–43.
- Leamer, E. E. (1985). Sensitivity analyses would help. *American Economic Review*, 75(3),
  308–313.
- Liu, Y., Kale, A., Althoff, T., & Heer, J. (2020). Boba: Authoring and visualizing
  multiverse analyses. [arXiv:2007.05551](https://arxiv.org/abs/2007.05551).
- MacKinnon, J. G., & White, H. (1985). Some heteroskedasticity-consistent covariance matrix
  estimators with improved finite sample properties. *Journal of Econometrics*, 29(3),
  305–325.
- Patel, C. J., Burford, B., & Ioannidis, J. P. A. (2015). Assessment of vibration of effects
  due to model specification can demonstrate the instability of observational associations.
  *Journal of Clinical Epidemiology*, 68(9), 1046–1058.
- Simonsohn, U., Simmons, J. P., & Nelson, L. D. (2020). Specification curve analysis.
  *Nature Human Behaviour*. <https://doi.org/10.1038/s41562-020-0912-z>
- Steegen, S., Tuerlinckx, F., Gelman, A., & Vanpaemel, W. (2016). Increasing transparency
  through a multiverse analysis. *Perspectives on Psychological Science*.
  <https://doi.org/10.1177/1745691616658637>
- Young, C., & Holsteen, K. (2017). Model uncertainty and robustness: A computational
  framework for multimodel analysis. *Sociological Methods & Research*, 46(1), 3–40.

The tools above cover far broader model spaces and, in several cases, formal inference that
SpecShift lacks. SpecShift's contribution is a narrow **workflow**: a declared baseline,
single-decision variants, per-decision changes in comparable units, a rule-based label that
keeps its evidence visible, and an audit trail in one report. No claim is made that these
elements are unavailable elsewhere.

## Project structure

```text
src/specshift/   audit, specifications, regression, sensitivity, classification,
                 visualization, reporting, datasets, utils, exceptions
tests/           numerical and behavioural tests
examples/        growth_regression.py
docs/            methodology.md
.github/         CI workflow, issue and pull request templates
```

## Testing

```bash
python -m pip install -e ".[test]"
python -m pytest
```

## Contributing and citation

See [CONTRIBUTING.md](CONTRIBUTING.md), [CHANGELOG.md](CHANGELOG.md) and
[CITATION.cff](CITATION.cff).

## Roadmap (not implemented)

Clustered and HAC errors; fixed effects; explicit user-chosen decision combinations; outcome
and control transformations; bootstrap intervals for differences between specifications;
CSV export helpers and a command-line interface.

## License

MIT. See [LICENSE](LICENSE).
