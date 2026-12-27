# Contributing to SpecShift

## Set up

```bash
python -m venv .venv
source .venv/bin/activate        # Windows PowerShell: .venv\Scripts\Activate.ps1
python -m pip install -e ".[test]"
python -m pytest
```

## Expectations for changes

- A numerical change needs a test against an independent reference (statsmodels' formula
  interface or a matrix formula), not only a check that the code runs.
- A bug fix needs a test that fails without the fix.
- Never drop rows or variables silently; count them and report them.
- A new variation type must change exactly one decision relative to the baseline, and report
  its effect in the same units as the baseline or not be comparable at all.
- Describe results as associations. Rankings are descriptive, not causal decompositions.
- Add new runtime dependencies only with a clear reason.
- Update `docs/methodology.md` and `CHANGELOG.md` when behaviour changes.

## Reporting a problem

Open an issue with a small reproducible example, preferably on synthetic data. Do not attach
confidential or personal data.
