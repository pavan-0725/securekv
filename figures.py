"""Render December report exhibits from the measured JSON files."""

import csv
import json
import os
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", str(Path.cwd() / ".mpl-cache"))
import matplotlib.pyplot as plt

out = Path("output/december")
out.mkdir(parents=True, exist_ok=True)
runs = json.loads(Path("synthetic_results.json").read_text())
skew = json.loads(Path("synthetic_followup_results.json").read_text())
long = json.loads(Path("qwen_followup_results.json").read_text())["results"]
blue, teal, orange = "#28476B", "#087B77", "#C65318"
plt.rcParams.update(
    {
        "font.size": 10,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.edgecolor": "#9CA8B3",
        "text.color": "#172F46",
        "legend.frameon": False,
        "pdf.fonttype": 42,
        "svg.fonttype": "none",
    }
)


def save(fig, name):
    for ext in ("pdf", "svg", "png"):
        fig.savefig(
            out / f"{name}.{ext}", dpi=320, bbox_inches="tight", pad_inches=0.12
        )
    plt.close(fig)


def bars(ax, labels, series, title, xlabel):
    width = 0.8 / len(series)
    for i, (name, color, values) in enumerate(series):
        coords = [j + (i - (len(series) - 1) / 2) * width for j in range(len(labels))]
        rects = ax.bar(coords, values, width * 0.91, label=name, color=color)
        ax.bar_label(
            rects,
            labels=[f"{v:.2f}".rstrip("0").rstrip(".") for v in values],
            fontsize=8,
            padding=2,
        )
    ax.set_xticks(range(len(labels)), labels)
    ax.set_xlabel(xlabel)
    ax.set_title(title, loc="left", weight="bold", pad=10, fontsize=12)
    ax.set_ylim(0, ax.get_ylim()[1] * 1.13)
    ax.set_axisbelow(True)
    ax.grid(axis="y", color="#DEE5EB")


def legend(fig, ax, n):
    fig.legend(
        *ax.get_legend_handles_labels(),
        loc="lower center",
        bbox_to_anchor=(0.5, 0.98),
        ncol=n,
    )


rows = []
for r in runs:
    f, p = r["continuations_at_shared_prefix"], r["padding_capacity"]
    configs = r["configurations"]
    for name, c in configs.items():
        assert c["hits"] == configs["dictionary"]["hits"] and c["recovered_bytes_match"]
        assert c["bytes_on_hits"] + c["bytes_on_first_misses"] == c["fetched_bytes"]
        rows.append(
            dict(
                fanout=f,
                capacity=p,
                configuration=name,
                **{k: v for k, v in c.items() if not isinstance(v, dict)},
            )
        )
with (out / "measurements.csv").open("w", newline="") as file:
    writer = csv.DictWriter(file, fieldnames=rows[0].keys())
    writer.writeheader()
    writer.writerows(rows)

fixed = [r["configurations"] for r in runs if r["padding_capacity"] == 8]
fig, ax = plt.subplots(figsize=(6.6, 2.8))
series = []
for key, label, color in [
    ("multimap", "Multimap", teal),
    ("padded", "Padded (P = 8)", orange),
]:
    counts = {
        int(k): v[0]
        for c in fixed
        for k, v in c[key]["true_list_size_to_response_counts"].items()
    }
    series.append((label, color, [counts[k] for k in sorted(counts)]))
bars(
    ax,
    sorted(counts),
    series,
    "Records returned per search",
    "Saved continuations under the queried prefix",
)
legend(fig, ax, 2)
save(fig, "01_response_volume")

fig, axes = plt.subplots(1, 2, figsize=(9, 3.2), layout="constrained")
labels = [
    f"{r['continuations_at_shared_prefix']}/{r['padding_capacity']}" for r in runs
]
for ax, metric, title in zip(
    axes,
    ["stored_bytes_ratio", "fetched_bytes_ratio"],
    ["Storage relative to dictionary (×)", "Transfer relative to dictionary (×)"],
    strict=True,
):
    bars(
        ax,
        labels,
        [
            (label, color, [r["configurations"][key][metric] for r in runs])
            for key, label, color in [
                ("multimap", "Multimap", teal),
                ("padded", "Padded", orange),
            ]
        ],
        title,
        "Continuations / capacity",
    )
    ax.axhline(1, color=blue, ls="--", lw=1, label="Dictionary (1×)")
legend(fig, axes[0], 3)
save(fig, "02_overhead")

fig, axes = plt.subplots(1, 2, figsize=(8.5, 3), layout="constrained")
for ax, configs, title in zip(
    axes,
    [fixed[1], runs[-1]["configurations"]],
    ["Five continuations, P = 8", "Eight continuations, P = 16"],
    strict=True,
):
    bars(
        ax,
        ["Dictionary", "Multimap", "Padded"],
        [
            (label, color, [c[metric] for c in configs.values()])
            for metric, label, color in [
                ("records_on_hits", "Hits", blue),
                ("records_on_first_misses", "First misses", orange),
            ]
        ],
        title,
        "Records fetched across the trace",
    )
legend(fig, axes[0], 2)
save(fig, "03_miss_cost")

fig, ax = plt.subplots(figsize=(7, 3.2))
groups = [r["comparisons"] for r in long]
labels = [str(r["cached_tokens"]) for r in long]
for y, group in enumerate(groups):
    assert all(c["restored_snapshot_bytes_match"] for c in group)
    for x, c in enumerate(group):
        equal = c["resumed_ids"] == c["full_prefill_ids"]
        assert (
            equal == c["match"]
            and len(c["resumed_ids"]) == len(c["full_prefill_ids"]) == 10
        )
        ax.barh(y, 0.98, left=x - 0.49, height=0.93, color=teal if equal else orange)
        ax.text(
            x,
            y,
            "Match"
            if equal
            else "First diff.\ntoken "
            + str(
                next(
                    i
                    for i, (a, b) in enumerate(
                        zip(c["resumed_ids"], c["full_prefill_ids"]), 1
                    )
                    if a != b
                )
            ),
            ha="center",
            va="center",
            color="white",
            weight="bold",
        )
ax.set_xticks(range(4), ["Fox · short", "Fox · long", "Cat · short", "Cat · long"])
ax.set_yticks(range(len(groups)), labels)
ax.invert_yaxis()
ax.set_ylabel("Cached tokens")
ax.set_title(
    "Qwen3 follow-up · Ten greedy tokens vs. full prefill", loc="left", weight="bold"
)
ax.spines[:].set_visible(False)
ax.tick_params(length=0)
save(fig, "04_qwen")

fig, ax = plt.subplots(figsize=(6.6, 2.9))
bars(
    ax,
    ["One continuation", "32 continuations"],
    [
        (
            label,
            color,
            [
                c[key]["fetched_bytes"] / c["dictionary"]["fetched_bytes"]
                for c in skew["workloads"].values()
            ],
        )
        for key, label, color in [
            ("dictionary", "Dictionary", blue),
            ("multimap", "Multimap", teal),
            ("padded", "Padded (P = 32)", orange),
        ]
    ],
    "Transfer relative to dictionary (×)",
    "Size of the most frequently queried second list",
)
legend(fig, ax, 3)
save(fig, "05_skew")
