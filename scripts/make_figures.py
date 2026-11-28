"""Generate every paper figure from results/ (vector PDF + 300-dpi PNG preview).

Usage:  python scripts/make_figures.py [--results DIR] [--out DIR]
Defaults: results/ and paper/figures/ under the project root. No number is typed by hand.

Style (journal print, matched to the manuscript):
  * every figure is exactly the text width of the Springer Nature template (372 pt = 5.15 in) and is placed at
    100% in the paper, so 7-8 pt figure text prints at the size of the table text;
  * Computer Modern (the manuscript's font; bundled with matplotlib, so nothing needs installing);
  * three colours that pass a colour-vision-deficiency check (Okabe-Ito blue, vermillion, green) plus grey;
    every series also has its own marker or line style, so the figures read in greyscale;
  * development = hollow circle (blue), test = filled square (vermillion) in every figure;
  * panel labels (a), (b), ... in the top-left corner; legends above the panels, never over data.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.dates as mdates  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from reguard.utils.handoff import PROJECT_ROOT, RESULTS_ROOT  # noqa: E402
from reguard.viz.assets import (DRIVER_LABEL, METHOD_LABEL, PROPOSER_LABEL, PROPOSERS,  # noqa: E402
                                SCORER_LABEL, SETTING_LABEL, Results)

W = 5.15                                       # text width of sn-jnl (372 pt), inches
BLUE, VERM, GREEN = "#0072B2", "#D55E00", "#009E73"   # validated categorical set (CVD-safe)
GREY, INK, RULE, LIGHT = "#7A7A7A", "#1A1A1A", "#4D4D4D", "#E4E4E4"
DEV_KW = dict(color=BLUE, marker="o", mfc="white", mew=1.1, ms=4.6, ls="none")
TEST_KW = dict(color=VERM, marker="s", ms=4.0, ls="none")


def style() -> None:
    plt.rcParams.update({
        "font.family": ["cmr10", "DejaVu Serif"],   # DejaVu only for glyphs cmr10 lacks (en dash)
        "mathtext.fontset": "cm",
        "axes.formatter.use_mathtext": True,           # cmr10 has no Unicode minus; use the math one
        "font.size": 8, "axes.labelsize": 8, "axes.titlesize": 8, "xtick.labelsize": 7, "ytick.labelsize": 7,
        "legend.fontsize": 7, "legend.frameon": False, "legend.handletextpad": 0.4, "legend.columnspacing": 1.4,
        "legend.borderaxespad": 0.2, "legend.numpoints": 1,
        "text.color": INK, "axes.labelcolor": INK, "axes.edgecolor": RULE, "axes.linewidth": 0.6,
        "xtick.color": RULE, "ytick.color": RULE, "xtick.labelcolor": INK, "ytick.labelcolor": INK,
        "xtick.direction": "out", "ytick.direction": "out", "xtick.major.size": 2.5, "ytick.major.size": 2.5,
        "xtick.major.width": 0.6, "ytick.major.width": 0.6,
        "axes.spines.top": False, "axes.spines.right": False, "axes.grid": False,
        "grid.color": LIGHT, "grid.linewidth": 0.5, "axes.axisbelow": True,
        "lines.linewidth": 1.2, "lines.solid_capstyle": "round",
        "figure.constrained_layout.use": True, "figure.constrained_layout.h_pad": 0.03,
        "figure.constrained_layout.w_pad": 0.03, "figure.constrained_layout.wspace": 0.06,
        "savefig.bbox": None, "pdf.fonttype": 42, "ps.fonttype": 42,
    })


def save(fig, out: Path, name: str, made: list) -> None:
    fig.savefig(out / f"{name}.pdf")
    fig.savefig(out / f"{name}.png", dpi=300)
    plt.close(fig)
    made.append(name)


def panel(ax, letter: str, text: str = "") -> None:
    ax.set_title(f"({letter})  {text}".rstrip(), loc="left", pad=4)


def ref_line(ax, x=None, y=None, dashed=False) -> None:
    kw = dict(color=GREY, lw=0.7, ls=(0, (3, 2)) if dashed else "-", zorder=1)
    ax.axvline(x, **kw) if x is not None else ax.axhline(y, **kw)


def dev_test_legend(fig, dev_label="Development (2003–2021)", test_label="Test (2022–2026)") -> None:
    h = [plt.Line2D([], [], **DEV_KW), plt.Line2D([], [], **TEST_KW)]
    fig.legend(h, [dev_label, test_label], loc="outside upper center", ncol=2)


def dev_test_dots(ax, y, dev, test, dev_ci=None, test_ci=None, off=0.16):
    """Development (hollow circle) above, test (filled square) below each row, with optional 95% whiskers."""
    for vals, ci, dy, kw in ((dev, dev_ci, -off, DEV_KW), (test, test_ci, off, TEST_KW)):
        yy = np.asarray(y, float) - dy
        if ci is not None:
            ax.hlines(yy, ci[0], ci[1], color=kw["color"], lw=0.9, zorder=2)
        ax.plot(vals, yy, zorder=3, **kw)


def row_axis(ax, y, labels) -> None:
    ax.set_yticks(y, labels)
    ax.tick_params(axis="y", length=0, pad=3)
    ax.spines["left"].set_visible(False)
    ax.grid(axis="x")
    ax.set_ylim(min(y) - 0.6, max(y) + 0.6)


# ---------------------------------------------------------------- E1
def fig_e1(R: Results, out: Path, made: list) -> None:
    d, t = R.e1_summary(False), R.e1_summary(True)
    settings = ["indomain", "lomo", "pooled", "us_only"]
    y = np.arange(len(settings))[::-1]
    fig, axes = plt.subplots(1, 3, figsize=(W, 2.35), sharey=True, layout="constrained")

    def get(df, model, col):
        s = df[df["model"] == model].set_index("setting")
        return np.array([s[col].get(k, np.nan) for k in settings])

    for ax, model, letter, name in ((axes[0], "ridge", "a", "Ridge"), (axes[1], "gbm", "b", "LightGBM")):
        dev_test_dots(ax, y, get(d, model, "pooled_r2_oos"), get(t, model, "pooled_r2_oos"),
                      (get(d, model, "r2_ci_lo"), get(d, model, "r2_ci_hi")),
                      (get(t, model, "r2_ci_lo"), get(t, model, "r2_ci_hi")))
        ref_line(ax, x=0)
        panel(ax, letter, name)
        ax.set_xlabel(r"Out-of-sample $R^2$")
    ax = axes[2]
    dev_test_dots(ax, y, get(d, "ridge", "mean_cov90"), get(t, "ridge", "mean_cov90"))
    ref_line(ax, x=0.90, dashed=True)
    ax.annotate("nominal", (0.90, y.max() + 0.45), xytext=(-3, 0), textcoords="offset points",
                ha="right", va="center", fontsize=6.5, color=GREY)
    panel(ax, "c", "Coverage, ridge")
    ax.set_xlabel("Coverage of 90% intervals")
    for a in axes:
        row_axis(a, y, [SETTING_LABEL[s] for s in settings])
    dev_test_legend(fig)
    save(fig, out, "fig_e1_transfer", made)


# ---------------------------------------------------------------- E2
def fig_e2(R: Results, out: Path, made: list) -> None:
    d, t = R.e2_scores(False), R.e2_scores(True)
    keep = [k for k in d.index if k in t.index]
    order = sorted(keep, key=lambda k: d.at[k, "auroc"])
    y = np.arange(len(order))
    fig, ax = plt.subplots(figsize=(W, 3.5), layout="constrained")
    for i, k in enumerate(order):                       # thin connector: how far each scorer moved
        lo, hi = sorted((d.at[k, "auroc"], t.at[k, "auroc"]))
        ax.hlines(i, lo, hi, color="#C8C8C8", lw=0.9, zorder=1)
    ax.plot(d.loc[order, "auroc"], y, zorder=3, **DEV_KW)
    ax.plot(t.loc[order, "auroc"], y, zorder=3, **TEST_KW)
    ref_line(ax, x=0.5, dashed=True)
    ax.annotate("chance", (0.5, len(order) - 0.4), xytext=(3, 0), textcoords="offset points",
                fontsize=6.5, color=GREY, va="center")
    row_axis(ax, y, [SCORER_LABEL.get(k, k) for k in order])
    ax.set_ylim(-0.7, len(order) - 0.1)
    for lab in ax.get_yticklabels():
        if lab.get_text().startswith("TRE"):
            lab.set_fontfamily(["cmb10", "DejaVu Serif"])                 # the two learned estimators, in bold
    ax.set_xlabel(r"Out-of-sample AUROC for calibration failure ($g_{\mathrm{cal}}$)")
    dev_test_legend(fig)
    save(fig, out, "fig_e2_auroc", made)


# ---------------------------------------------------------------- E3
E3_METHODS = [("fixed", GREY, (0, (1.2, 1.4)), "o"), ("aci_target", BLUE, (0, (4, 1.6)), "s"),
              ("pool_aci", GREEN, "-", "D")]


def fig_e3(R: Results, out: Path, made: list) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(W, 2.35), layout="constrained",
                             gridspec_kw=dict(width_ratios=[1.35, 1, 1]))
    c = R.csv("e3", "curves.csv").set_index("day")
    ax = axes[0]
    for m, col, ls, _ in E3_METHODS:
        s = c[m].rolling(20, min_periods=5).mean()
        ax.plot(s.index + 1, 100 * s.to_numpy(), color=col, ls=ls, lw=1.5 if m == "pool_aci" else 1.1,
                label=METHOD_LABEL[m])
    ref_line(ax, y=5)
    ax.set_xlim(1, c.index.max() + 1)
    ax.set_xlabel("Trading days since entry")
    ax.set_ylabel("Exceedance frequency (%)")
    panel(ax, "a", "Development")
    hz, hl = ["gap_20", "gap_60", "gap_120", "gap_full"], ["20", "60", "120", "All"]
    for ax, variant, letter, name in ((axes[1], "primary", "b", r"Test, $\alpha=5\%$"),
                                      (axes[2], "alpha_0.01", "c", r"Test, $\alpha=1\%$")):
        g = R.e3_gaps(True, variant)
        x = np.arange(len(hz))
        for m, col, ls, mk in E3_METHODS:
            ax.plot(x, 100 * g.loc[m, hz].to_numpy(), color=col, ls=ls, marker=mk, ms=3.6,
                    lw=1.5 if m == "pool_aci" else 1.1, mfc=col if m == "pool_aci" else "white", mew=1.0)
        ax.set_xticks(x, hl)
        ax.set_xlim(-0.3, len(hz) - 0.7)
        ax.set_ylim(bottom=0)
        ax.grid(axis="y")
        ax.set_xlabel("Days after entry")
        panel(ax, letter, name)
    axes[1].set_ylabel(r"Calibration gap $|\mathrm{BEF}-\alpha|$ (pp)")
    h = [plt.Line2D([], [], color=col, ls=ls, marker=mk, ms=3.6, lw=1.5 if m == "pool_aci" else 1.1,
                    mfc=col if m == "pool_aci" else "white", mew=1.0) for m, col, ls, mk in E3_METHODS]
    fig.legend(h, [METHOD_LABEL[m] for m, *_ in E3_METHODS], loc="outside upper center", ncol=3,
               handlelength=2.6)
    save(fig, out, "fig_e3_coldstart", made)


# ---------------------------------------------------------------- E4
def fig_e4(R: Results, out: Path, made: list) -> None:
    y = np.arange(len(PROPOSERS))[::-1]
    labels = [PROPOSER_LABEL[p] for p in PROPOSERS]
    fig, axes = plt.subplots(1, 2, figsize=(W, 2.2), sharey=True, layout="constrained")
    h5d, h5t = (R.e4(t, "h5.csv").set_index("proposer").loc[PROPOSERS] for t in (False, True))
    dev_test_dots(axes[0], y, 100 * h5d["delta_cvar95"], 100 * h5t["delta_cvar95"],
                  (100 * h5d["ci_lo"], 100 * h5d["ci_hi"]), (100 * h5t["ci_lo"], 100 * h5t["ci_hi"]))
    ref_line(axes[0], x=0)
    axes[0].set_xlabel(r"Change in daily CVaR$_{95}$ (pp)")
    panel(axes[0], "a", "Tail risk (H5)")
    h6d, h6t = (R.e4(t, "h6.csv").set_index("proposer").loc[PROPOSERS] for t in (False, True))
    dev_test_dots(axes[1], y, h6d["sharpe_loss"], h6t["sharpe_loss"])
    ref_line(axes[1], x=0)
    ref_line(axes[1], x=0.15, dashed=True)
    axes[1].annotate("limit", (0.15, y.max() + 0.45), xytext=(3, 0), textcoords="offset points",
                     fontsize=6.5, color=GREY, va="center")
    axes[1].set_xlabel("Loss in annualised Sharpe ratio")
    panel(axes[1], "b", "Cost of caution (H6)")
    for a in axes:
        row_axis(a, y, labels)
    dev_test_legend(fig, dev_label="Development (2018–2021)")
    save(fig, out, "fig_e4_governance", made)

    # test period: wealth (top) and governed relative to ungoverned (bottom), one column per proposer
    ds = R.csv("test_e4", "daily_series.csv", parse_dates=["date"])
    fig, axes = plt.subplots(2, 5, figsize=(W, 2.75), sharex=True, sharey="row", layout="constrained",
                             gridspec_kw=dict(height_ratios=[1.6, 1]))
    for j, p in enumerate(PROPOSERS):
        w = {}
        for gov in (False, True):
            s = ds[(ds["proposer"] == p) & (ds["governed"] == gov)].set_index("date")["net"]
            w[gov] = np.exp(np.log1p(s).cumsum())
        top, bot = axes[0, j], axes[1, j]
        top.plot(w[False].index, w[False], color=GREY, lw=0.8, label="Ungoverned")
        top.plot(w[True].index, w[True], color=VERM, lw=1.0, label="Governed")
        ref_line(top, y=1)
        top.set_title(PROPOSER_LABEL[p], fontsize=7.5, pad=3)
        rel = 100 * (w[True] / w[False].reindex(w[True].index) - 1)
        bot.fill_between(rel.index, 0, rel, where=rel >= 0, color=GREEN, alpha=0.35, lw=0)
        bot.fill_between(rel.index, 0, rel, where=rel < 0, color=VERM, alpha=0.30, lw=0)
        bot.plot(rel.index, rel, color=INK, lw=0.6)
        ref_line(bot, y=0)
        bot.xaxis.set_major_locator(mdates.YearLocator(2))
        bot.xaxis.set_major_formatter(mdates.DateFormatter("’%y"))
        for a in (top, bot):
            a.grid(axis="y")
    axes[0, 0].set_ylabel("Wealth (start = 1)")
    axes[1, 0].set_ylabel("Governed vs\nungoverned (%)")
    h = [plt.Line2D([], [], color=GREY, lw=0.8), plt.Line2D([], [], color=VERM, lw=1.0)]
    fig.legend(h, ["Ungoverned", "Governed"], loc="outside upper center", ncol=2)
    save(fig, out, "fig_e4_wealth_test", made)


# ---------------------------------------------------------------- E8
def fig_e8(R: Results, out: Path, made: list) -> None:
    d, t = R.e8_importance(False), R.e8_importance(True)
    order = d.sort_values().index.tolist()
    y = np.arange(len(order))
    fig, axes = plt.subplots(1, 2, figsize=(W, 2.45), layout="constrained",
                             gridspec_kw=dict(width_ratios=[1.05, 1]))
    ax = axes[0]
    dv, tv = 100 * d.loc[order].to_numpy(), 100 * t.reindex(order).to_numpy()
    ax.hlines(y, np.fmin(dv, tv), np.fmax(dv, tv), color="#C8C8C8", lw=0.9, zorder=1)
    ax.plot(dv, y, zorder=3, **DEV_KW)
    ax.plot(tv, y, zorder=3, **TEST_KW)
    row_axis(ax, y, [DRIVER_LABEL.get(k, k) for k in order])
    ax.set_xlim(left=-2)
    ax.set_xlabel("Share of grouped importance (%)")
    panel(ax, "a", "Associated characteristics")
    m = R.csv("e8", "market_map.csv")
    ax = axes[1]
    for em, mk, face, edge in ((0, "o", "white", GREY), (1, "^", GREEN, GREEN)):
        s = m[m["em"] == em]
        ax.scatter(100 * s["vol_level"], 100 * s["failure_rate"], marker=mk, s=16, facecolor=face,
                   edgecolor=edge, linewidth=0.9, zorder=3)
    base = m["failure_rate"].mul(m["episodes"]).sum() / m["episodes"].sum()
    ref_line(ax, y=100 * base, dashed=True)
    ax.annotate("all markets", (100 * m["vol_level"].max(), 100 * base), xytext=(0, -2),
                textcoords="offset points", fontsize=6.5, color=GREY, ha="right", va="top")
    for _, r in m.nlargest(5, "failure_rate").iterrows():
        ax.annotate(r["market"], (100 * r["vol_level"], 100 * r["failure_rate"]), xytext=(3, 1),
                    textcoords="offset points", fontsize=6.5, color=INK)
    ax.grid(axis="both")
    ax.set_xlabel("Mean annualised volatility (%)")
    ax.set_ylabel("Episodes with failure (%)")
    panel(ax, "b", "Failure rate by market")
    h = [plt.Line2D([], [], **DEV_KW), plt.Line2D([], [], **TEST_KW),
         plt.Line2D([], [], marker="o", ls="none", mfc="white", mec=GREY, ms=4),
         plt.Line2D([], [], marker="^", ls="none", color=GREEN, ms=4.4)]
    fig.legend(h, ["Development", "Test", "Developed market", "Emerging market"], loc="outside upper center",
               ncol=4)
    save(fig, out, "fig_e8_drivers", made)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default=str(RESULTS_ROOT))
    ap.add_argument("--out", default=str(PROJECT_ROOT / "paper" / "figures"))
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    style()
    R, made = Results(Path(a.results)), []
    for f in (fig_e1, fig_e2, fig_e3, fig_e4, fig_e8):
        f(R, out, made)
    print(f"{len(made)} figures written to {out}: " + ", ".join(made))


if __name__ == "__main__":
    main()
