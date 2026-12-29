"""Figure for the drift monitor: reports/figures/drift_monitor.png."""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
INK, INK2, GRID = "#1f1f1f", "#6b6b6b", "#e6e6e6"


def _style(ax):
    for s in ["top", "right"]:
        ax.spines[s].set_visible(False)
    for s in ["left", "bottom"]:
        ax.spines[s].set_color(GRID)
    ax.tick_params(colors=INK2, labelsize=9)
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def drift_figure(report, df, path, drift_start="2026-07-01",
                 lines=(("courier=Shadowfax / tier=3", "Shadowfax, tier 3", ORANGE),
                        ("utm_source=meta_ads", "Meta ads", BLUE), ("all orders", "All orders", AQUA))):
    """Left: weekly gap (actual - predicted) per segment, filled dots = confirmed alert.
    Right: Shadowfax tier 3 by month: actual vs frozen model vs model + quick fix."""
    fig, (a, b) = plt.subplots(1, 2, figsize=(13, 4.6), gridspec_kw={"width_ratios": [1.45, 1]})
    for seg, name, col in lines:
        r = report[report.segment == seg].sort_values("run_date")
        a.plot(r.run_date, r.gap * 100, color=col, lw=2)
        c = r[r.confirmed]
        a.scatter(c.run_date, c.gap * 100, s=42, color=col, edgecolor="white", linewidth=2, zorder=3)
        a.annotate(name, (r.run_date.iloc[-1], r.gap.iloc[-1] * 100), xytext=(6, 0), textcoords="offset points",
                   va="center", fontsize=9, color=INK)
    a.axhline(0, color=INK2, lw=1)
    d0 = pd.Timestamp(drift_start)
    a.axvline(d0, color=INK2, lw=1, ls=":")
    a.text(d0, a.get_ylim()[1], " drift starts (orders)", fontsize=8.5, color=INK2, va="top")
    a.set_title("Weekly check: actual minus predicted RTO rate (points)\nfilled dot = confirmed alert (2 weeks in a row)",
                loc="left", fontsize=10.5, color=INK)
    a.set_xlim(right=report.run_date.max() + pd.Timedelta(days=24))
    a.set_xlabel("date of the weekly check (it sees orders placed 16-44 days earlier)", fontsize=9, color=INK2)
    _style(a)

    s = df[(df.courier == "Shadowfax") & (df.tier == 3)].copy()
    m = s.groupby(s.order_ts.dt.to_period("M"))[["is_rto", "risk", "patched"]].mean() * 100
    x = range(len(m))
    for col, name, colr, ls in [("is_rto", "Actual", INK, "-"), ("risk", "Model (frozen)", BLUE, "-"),
                                ("patched", "Model + quick fix", ORANGE, "--")]:
        b.plot(x, m[col], color=colr, lw=2, ls=ls, marker="o", ms=6, mec="white", mew=1.5)
        b.annotate(name, (len(m) - 1, m[col].iloc[-1]), xytext=(8, 0), textcoords="offset points", va="center",
                   fontsize=9, color=INK)
    b.set_xticks(list(x), [p.strftime("%b") for p in m.index])
    b.set_xlim(-0.3, len(m) + 0.9)
    b.set_title("Shadowfax, tier 3: RTO rate by order month (%)", loc="left", fontsize=10.5, color=INK)
    _style(b)
    fig.tight_layout()
    fig.savefig(path, dpi=150, facecolor="white")
    plt.close(fig)
    return path
