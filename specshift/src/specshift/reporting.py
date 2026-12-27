"""Self-contained HTML report built only from stored results."""
from __future__ import annotations

import base64
import io
import json
import platform
from html import escape
from typing import TYPE_CHECKING

import matplotlib
import numpy as np
import pandas as pd
import statsmodels

from . import visualization

if TYPE_CHECKING:
    from .audit import AuditResults

CSS = """
:root{color-scheme:light}
body{font:16px/1.55 Charter,Georgia,serif;color:#1d242b;background:#fff;max-width:60rem;
margin:2rem auto;padding:0 1rem}
h1,h2,h3{line-height:1.2}h2{margin-top:2.5rem;border-bottom:1px solid #1d242b;padding-bottom:.3rem}
.scroll{overflow-x:auto}table{border-collapse:collapse;font:13px/1.4 system-ui,sans-serif;
font-variant-numeric:tabular-nums;width:100%}
th,td{padding:.35rem .6rem;border-bottom:1px solid #d8dde2;text-align:right;vertical-align:top}
th:first-child,td:first-child,td.text,th.text{text-align:left}
img{max-width:100%}pre{overflow-x:auto;background:#f3f5f7;padding:1rem;font-size:12px}
.verdict{font-size:1.15rem;border-left:4px solid #2b6c99;padding:.2rem 1rem}
@page{size:A4 landscape;margin:12mm}
@media print{body{max-width:none;margin:0}.scroll{overflow:visible}table{font-size:8.5px}
th,td{padding:.2rem .15rem}td:not(.text){white-space:nowrap}td.text{overflow-wrap:anywhere}h2{break-after:avoid}img{break-inside:avoid;max-height:165mm}
pre{white-space:pre-wrap}}
"""


def _fmt(value: object) -> str:
    if value is None or value is pd.NA or (isinstance(value, float) and np.isnan(value)):
        return "—"
    if isinstance(value, (bool, np.bool_)):
        return "yes" if value else "no"
    if isinstance(value, (float, np.floating)):
        return f"{value:.4g}"
    return str(value)


def _table(frame: pd.DataFrame) -> str:
    text = [not pd.api.types.is_numeric_dtype(frame[c]) for c in frame.columns]

    headers = [str(c).replace("_", " ") for c in frame.columns]

    def cells(tag: str, values) -> str:
        return "".join(
            f'<{tag}{" class=text" if is_text else ""}>{escape(_fmt(v))}</{tag}>'
            for v, is_text in zip(values, text))

    body = "".join(f"<tr>{cells('td', row)}</tr>"
                   for row in frame.itertuples(index=False, name=None))
    return (f'<div class="scroll"><table><thead><tr>{cells("th", headers)}</tr></thead>'
            f"<tbody>{body}</tbody></table></div>")


def _image(results: "AuditResults", kind: str) -> str:
    buffer = io.BytesIO()
    visualization.make_figure(results, kind).savefig(buffer, format="png", dpi=130)
    encoded = base64.b64encode(buffer.getvalue()).decode()
    return f'<img alt="{kind} plot" src="data:image/png;base64,{encoded}">'


def _interpretation(results: "AuditResults", ranking: pd.DataFrame) -> str:
    base, alpha = results.baseline, results.thresholds.alpha
    status = "distinguishable" if base.p_value < alpha else "not distinguishable"
    sentences = [
        f"In the baseline, a one-unit difference in {results.target} is associated with a "
        f"{base.effect:.4g} difference in {results.outcome}, conditional on the controls "
        f"(p = {base.p_value:.3g}; {status} from zero at alpha = {alpha:g})."
    ]
    if len(ranking):
        top = ranking.iloc[0]
        if top["max_abs_delta"] > 0:
            sentences.append(
                f"Among the alternatives tested, the largest change came from "
                f"“{top['description']}” ({top['category']}), which moved the estimate by "
                f"{top['delta']:+.4g} to {top['effect']:.4g}.")
        else:
            sentences.append("No tested alternative changed the point estimate.")
        sentences.append(
            "This ranking depends on which alternatives were chosen; it is not a causal "
            "decomposition and does not show which specification is correct.")
    return " ".join(sentences)


def render(results: "AuditResults", research_question: str | None, data_note: str | None) -> str:
    """Return the report as an HTML string."""
    base, config = results.baseline, results.config
    question = research_question or (
        f"How sensitive is the estimated association between {results.target} and "
        f"{results.outcome} to the tested analytical choices?")
    verdict = results.classification()
    ranking = results.sensitivity()
    summary = results.summary()
    comparisons = results.comparisons()

    used = [results.outcome, results.target]
    used += sorted({c for r in results.results.values() for c in r.spec.controls})
    described = results.data[used].astype(float).describe().T.reset_index(names="variable")
    described["missing"] = results.data[used].isna().sum().to_numpy()

    spec_table = summary[["spec_id", "category", "description", "changes", "status", "n_obs",
                          "n_outside_period", "n_filtered", "n_missing", "n_outliers",
                          "cov_type"]].copy()
    spec_table["changes"] = spec_table["changes"].map(
        lambda c: json.dumps(c, default=str) if c else "none")
    estimates = summary.loc[summary["status"] == "ok", [
        "spec_id", "description", "n_obs", "effect", "std_error", "ci_low", "ci_high",
        "p_value", "r_squared", "adj_r_squared"]]
    ok = comparisons[comparisons["status"] == "ok"]
    changes = ok[["spec_id", "delta", "percentage_change", "sign_reversal", "significance_change",
                  "ci_overlap", "se_change", "r_squared_change", "sample_changed",
                  "delta_same_sample", "delta_from_sample"]]
    failures = summary.loc[summary["status"] != "ok", ["spec_id", "description", "error"]]

    ranges = [f"<li>{escape(r.spec.spec_id)}: {r.marginal_effect_range[0]:.4g} to "
              f"{r.marginal_effect_range[1]:.4g}</li>"
              for r in results.results.values() if r.ok and r.marginal_effect_range]
    diagnostics = pd.DataFrame(
        [{"spec_id": r.spec.spec_id, **r.diagnostics}
         for r in results.results.values() if r.ok])
    reproducibility = json.dumps({
        "config": config,
        "specifications": {k: dict(r.spec.changes) for k, r in results.results.items()},
        "data_sha256": results.data_sha256,
        "versions": {"python": platform.python_version(), "numpy": np.__version__,
                     "pandas": pd.__version__, "statsmodels": statsmodels.__version__,
                     "matplotlib": matplotlib.__version__},
    }, indent=2, default=str)

    sections = [
        "<h1>SpecShift specification audit</h1>",
        f"<h2>Research question</h2><p>{escape(question)}</p>",
        f'<p class="verdict"><strong>{escape(verdict.label)}.</strong> '
        f"{escape(verdict.explanation)}</p>",
        "<h2>Dataset</h2>",
        f"<p><strong>Data note:</strong> {escape(data_note)}</p>" if data_note else "",
        f"<p>{len(results.data)} rows, {results.data.shape[1]} columns. Statistics below "
        "describe all supplied rows, before any restriction.</p>", _table(described),
        "<h2>Baseline specification</h2>",
        f"<p>OLS of {escape(results.outcome)} on {escape(results.target)} and controls "
        f"({escape(', '.join(config['controls']) or 'none')}); intercept: "
        f"{_fmt(config['add_intercept'])}; standard errors: {escape(config['cov_type'])}; "
        f"period: {escape(str(config['sample_period'] or 'all'))}; filter: "
        f"{escape(config['sample_query'] or 'none')}. n = {base.n_obs}, "
        f"R² = {base.r_squared:.4f}, adjusted R² = {base.adj_r_squared:.4f}.</p>",
        _table(base.coefficients.reset_index(names="term")),
        "<h2>Specifications tested</h2>", _table(spec_table),
        "<h2>Coefficient comparison</h2>",
        "<p>“effect” is the average marginal effect of the target in original units "
        "(equal to its coefficient in linear specifications).</p>",
        _table(estimates), _image(results, "coefficients"), _image(results, "intervals"),
        "<h2>Changes from baseline</h2>", _table(changes), _image(results, "changes"),
        "<p>Overlapping intervals are not a test that two estimates are equal. "
        "“delta_same_sample” compares both specifications on their common rows; "
        "“delta_from_sample” is the remainder.</p>",
        (f"<p>Range of observation-level marginal effects for nonlinear forms:</p>"
         f"<ul>{''.join(ranges)}</ul>") if ranges else "",
        "<h2>Sensitivity ranking</h2>", _table(ranking), _image(results, "ranking"),
        "<h2>Stability classification</h2>",
        f"<p>{escape(verdict.label)}. Rules, in order of precedence: sign reversal; relative "
        f"change above {results.thresholds.magnitude:.0%}; change of significance at "
        f"alpha = {results.thresholds.alpha:g}; otherwise stable. Sign reversals: "
        f"{escape(', '.join(verdict.sign_reversal_specs) or 'none')}. Significance changes: "
        f"{escape(', '.join(verdict.significance_change_specs) or 'none')}. Large changes: "
        f"{escape(', '.join(verdict.large_change_specs) or 'none')}.</p>",
        ("<h2>Failed specifications</h2>" + _table(failures)) if len(failures) else "",
        "<h2>Residual diagnostics</h2>", _table(diagnostics),
        "<h2>Methodological interpretation</h2>",
        f"<p>{escape(_interpretation(results, ranking))}</p>",
        "<h2>Limitations</h2><ul>"
        "<li>OLS estimates are conditional associations. Neither stability nor statistical "
        "significance establishes causality.</li>"
        "<li>Only the listed alternatives were tested, one at a time; interactions between "
        "decisions are not examined.</li>"
        "<li>Screening outliers on the outcome selects on the dependent variable and can bias "
        "estimates.</li>"
        "<li>No clustered or autocorrelation-robust standard errors, and no joint inference "
        "across specifications or multiple-testing correction.</li></ul>",
        f"<h2>Audit trail</h2><pre>{escape(reproducibility)}</pre>",
    ]
    return ('<!doctype html><html lang="en"><head><meta charset="utf-8">'
            '<meta name="viewport" content="width=device-width, initial-scale=1">'
            f"<title>SpecShift specification audit</title><style>{CSS}</style></head><body>"
            + "".join(sections) + "</body></html>")
