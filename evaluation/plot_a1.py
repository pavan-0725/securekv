"""Figure for the A1 check-in: leakage vs efficiency over B (Phase T13).

Implements: the first points of the leakage-vs-efficiency study (Proposal
§8.3): how precisely A1 recovers lengths and links as the block size B grows,
next to what B costs in cache reuse (hit rate), per domain granularity.
Role: python -m evaluation.plot_a1 [results/a1_table.csv] [results/a1_figure.png]
reads the table written by eval_a1 and saves one figure (format from suffix).
The only module that imports matplotlib.
Public API: plot, main.
Decisions applied: D3, D7, D16.

Layout: four small multiples sharing the B axis (prompt-length MAE, output-
length MAE, link F1, hit rate) instead of a second y-axis on one plot: the
measures have different units and a dual-axis chart invites false
comparisons. No-leakage baselines are drawn as grey dashed lines.
"""

from __future__ import annotations

import csv
import math
import sys
from collections import defaultdict
from pathlib import Path

# Validated categorical slots 1-3 (all-pairs CVD dE >= 9.2, normal-vision
# dE >= 24); marker shapes are the secondary encoding, and a1_table.csv is
# the table view, so identity never rests on colour alone
SERIES = {
    "global": ("#2a78d6", "o"),
    "org": ("#eb6834", "s"),
    "user": ("#1baf7a", "^"),
}
# small horizontal dodge (in log2 units of B) so identical series stay visible;
# A1 barely depends on granularity, so the lines often coincide (plan §6, T13)
DODGE = {"global": -0.07, "org": 0.0, "user": 0.07}
TEXT, TEXT_2, MUTED, GRID, SURFACE = "#0b0b0b", "#52514e", "#898781", "#e1e0d9", "#fcfcfb"
BASELINE = "#898781"

PANELS = [
    ("mae_x", "base_mae_x", "Prompt length |x|: MAE (tokens)", "median baseline"),
    ("mae_y", "base_mae_y", "Output length |y|: MAE (tokens)", "median baseline"),
    ("link_f1", "base_link_f1", "Turn linking: F1", "previous-request baseline"),
    ("hit_rate", None, "Cache hit rate", None),
]


def _num(s: str) -> float:
    return float(s) if s not in ("", "None") else math.nan


def _read(table: Path) -> list[dict[str, str]]:
    with table.open(newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def plot(table: str | Path, out: str | Path) -> Path:
    """Draw the A1 figure from a1_table.csv.

    Args:
        table: CSV written by evaluation.eval_a1.
        out: output image path; the suffix picks the format (.png, .pdf, .svg).

    Returns:
        The output path.

    Raises:
        ValueError: if the table has no rows with a block size.
    """
    import matplotlib

    matplotlib.use("Agg")  # headless: files only
    import matplotlib.pyplot as plt

    rows = [r for r in _read(Path(table)) if r.get("block_size") not in (None, "", "None")]
    if not rows:
        raise ValueError(f"{table}: no rows with a block_size")
    by_gran: dict[str, list[dict[str, str]]] = defaultdict(list)
    for r in rows:
        by_gran[r.get("granularity") or "unknown"].append(r)
    bs = sorted({int(float(r["block_size"])) for r in rows})

    plt.rcParams.update({"font.size": 9, "axes.edgecolor": MUTED, "axes.labelcolor": TEXT_2,
                         "xtick.color": MUTED, "ytick.color": MUTED, "text.color": TEXT})
    fig, axes = plt.subplots(1, len(PANELS), figsize=(11, 2.9), sharex=True,
                             facecolor=SURFACE, constrained_layout=True)
    for ax, (key, base_key, title, base_label) in zip(axes, PANELS):
        ax.set_facecolor(SURFACE)
        ax.set_title(title, fontsize=9, color=TEXT, loc="left")
        ax.grid(axis="y", color=GRID, linewidth=0.6)
        ax.set_axisbelow(True)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        # baseline: mean over granularities at each B (it uses no leakage)
        base: list[float] = []
        if base_key:
            for b in bs:
                vals = [_num(r[base_key]) for r in rows if int(float(r["block_size"])) == b]
                vals = [v for v in vals if not math.isnan(v)]
                base.append(sum(vals) / len(vals) if vals else math.nan)
            ax.plot(bs, base, color=BASELINE, linestyle=(0, (4, 3)), linewidth=1.2, zorder=1)
            # direct label just above the line's left end (no legend box over data)
            if not math.isnan(base[0]):
                ax.annotate(base_label, (bs[0], base[0]), xytext=(0, 4),
                            textcoords="offset points", fontsize=7, color=TEXT_2,
                            va="bottom")
        top = 0.0
        for gran in [g for g in SERIES if g in by_gran] + [g for g in by_gran
                                                           if g not in SERIES]:
            color, marker = SERIES.get(gran, (TEXT_2, "D"))
            pts = sorted((int(float(r["block_size"])), _num(r[key])) for r in by_gran[gran])
            xs = [b * 2 ** DODGE.get(gran, 0.0) for b, _ in pts]
            ys = [v for _, v in pts]
            top = max([top] + [v for v in ys if not math.isnan(v)])
            # surface-coloured marker edge keeps overlapping series legible
            ax.plot(xs, ys, color=color, marker=marker, markersize=6,
                    markeredgecolor=SURFACE, markeredgewidth=1.2, linewidth=1.5,
                    label=gran, zorder=2)
        if key in ("link_f1", "hit_rate"):
            ax.set_ylim(-0.02, 1.12)
        else:
            base_top = max([v for v in base if not math.isnan(v)], default=0.0)
            ax.set_ylim(0, 1.15 * max(top, base_top) or 1.0)
        ax.set_xscale("log", base=2)
        ax.set_xlim(bs[0] / 1.5, bs[-1] * 1.5)
        ax.set_xticks(bs, [str(b) for b in bs])
        ax.minorticks_off()
        ax.set_xlabel("block size B (tokens)")
    handles = [h for h in axes[-1].get_lines()]
    fig.legend(handles, [h.get_label() for h in handles], title="domain granularity",
               loc="outside upper right", ncol=len(handles), frameon=False, fontsize=8,
               title_fontsize=8, labelcolor=TEXT_2)
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=200, facecolor=SURFACE)
    plt.close(fig)
    return out


def main(argv: list[str] | None = None) -> int:
    """CLI: python -m evaluation.plot_a1 [table.csv] [figure.png|.pdf]."""
    args = list(sys.argv[1:] if argv is None else argv)
    table = Path(args[0]) if args else Path("results/a1_table.csv")
    out = Path(args[1]) if len(args) > 1 else table.with_name("a1_figure.png")
    print(f"wrote {plot(table, out)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
