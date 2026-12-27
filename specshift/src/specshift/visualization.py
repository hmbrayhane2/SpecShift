"""Matplotlib figures."""
from __future__ import annotations

from textwrap import fill
from typing import TYPE_CHECKING, Callable

from matplotlib.figure import Figure

from .exceptions import InvalidConfigurationError

if TYPE_CHECKING:
    from .audit import AuditResults

PLOT_KINDS = ("coefficients", "changes", "intervals", "ranking")
BASE, ALT, REVERSED = "#222222", "#2b6c99", "#c0504d"


def make_figure(results: "AuditResults", kind: str, factory: Callable = Figure):
    """Build one figure. ``factory`` creates it (``Figure`` needs no GUI backend)."""
    if kind not in PLOT_KINDS:
        raise InvalidConfigurationError(f"kind must be one of {PLOT_KINDS}.")
    ok = [r for r in results.results.values() if r.ok]
    comparisons = results.comparisons()
    comparisons = comparisons[comparisons["status"] == "ok"]
    ranking = results.sensitivity()
    n_rows = {"coefficients": len(ok), "intervals": len(ok),
              "changes": len(comparisons), "ranking": len(ranking)}[kind]
    fig = factory(figsize=(9, max(3.4, 0.55 * n_rows + 1.8)), layout="constrained")
    ax = fig.subplots()
    base = results.baseline
    effect_label = f"Average marginal effect of {results.target} on {results.outcome}"
    labels = [fill(f"{r.spec.spec_id}  {r.spec.description} (n={r.n_obs})", 42) for r in ok]
    effect_label = fill(effect_label, 70)

    def color(r) -> str:
        if r is base:
            return BASE
        return REVERSED if r.effect * base.effect < 0 else ALT

    def annotate(bars, fmt: str) -> None:
        ax.bar_label(bars, fmt=fmt, padding=3, fontsize=8)
        ax.margins(x=0.14)

    def mark_reversals() -> None:
        if any(color(r) == REVERSED for r in ok):
            ax.plot([], [], "s", color=REVERSED, label="Sign reversed")

    if kind == "coefficients":
        bars = ax.barh(labels, [r.effect for r in ok], color=[color(r) for r in ok], height=0.6)
        annotate(bars, "{:.3g}")
        ax.axvline(base.effect, color=BASE, linestyle="--", linewidth=1, label="Baseline estimate")
        mark_reversals()
        ax.set(title="Estimates by specification", xlabel=effect_label, ylabel="Specification")
    elif kind == "intervals":
        ax.axvspan(base.ci_low, base.ci_high, color="0.9", label="Baseline interval")
        for y, r in enumerate(ok):
            ax.errorbar(r.effect, y, xerr=[[r.effect - r.ci_low], [r.ci_high - r.effect]],
                        fmt="s" if r is base else "o", color=color(r), capsize=3)
        ax.set_yticks(range(len(ok)), labels)
        mark_reversals()
        level = f"{(1 - results.thresholds.alpha) * 100:g}%"
        ax.set(title=f"{level} confidence intervals", xlabel=effect_label, ylabel="Specification")
    elif kind == "changes":
        names = [fill(f"{row.spec_id}  {row.description}", 42) for row in comparisons.itertuples()]
        if names:
            bars = ax.barh(
                names, comparisons["delta"].astype(float), height=0.6, label="Variant minus baseline",
                color=[REVERSED if flag else ALT for flag in comparisons["sign_reversal"]])
            annotate(bars, "{:+.3g}")
            mark_reversals()
        ax.set(title="Change from baseline", xlabel="Difference in estimate (variant − baseline)",
               ylabel="Specification")
    else:
        if len(ranking):
            bars = ax.barh(list(ranking["category"]), ranking["max_abs_delta"].astype(float),
                           color=ALT, height=0.6, label="Largest change among tested alternatives")
            annotate(bars, "{:.3g}")
        ax.set(title="Sensitivity by decision category (tested alternatives only)",
               xlabel="Largest absolute change from baseline estimate", ylabel="Decision category")

    if n_rows == 0:
        ax.text(0.5, 0.5, "No alternative specification was estimated", ha="center",
                transform=ax.transAxes)
        ax.set_yticks([])
    ax.axvline(0, color="0.45", linewidth=1, label="Zero")
    ax.invert_yaxis()
    ax.spines[["top", "right"]].set_visible(False)
    fig.legend(loc="outside lower center", ncols=3, frameon=False)
    return fig
