"""Chart TTFT against shared-prefix length (B) and reuse ratio (E) for one run.

    cd python && python3 -m lab.plot ../results/<run_id>
"""

import csv
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

SURFACE, INK, MUTED, GRID = "#fcfcfb", "#0b0b0b", "#52514e", "#e4e3df"
# Fixed series order: cold first, cached second.
SERIES = (("cache_off", "Cold (cache reset)", "#2a78d6", "o"),
          ("cache_on", "Prefix cache on", "#eb6834", "s"))


def main():
    out = Path(sys.argv[1])
    with (out / "cache_results.csv").open() as handle:
        rows = list(csv.DictReader(handle))
    manifest = json.loads((out / "manifest.json").read_text())

    plt.rcParams.update({"font.size": 10, "text.color": INK, "axes.labelcolor": MUTED,
                         "xtick.color": MUTED, "ytick.color": MUTED, "axes.edgecolor": GRID})
    figure, axes = plt.subplots(1, 2, figsize=(10, 4.2), sharey=True, facecolor=SURFACE)
    panels = (("B", "Shared prefix (tokens)", "Longer shared prefix (median)"),
              ("E", "Requests reusing the prefix (%)", "Reuse frequency, 1,024-token prefix (mean)"))
    for axis, (experiment, xlabel, title) in zip(axes, panels):
        for condition, label, color, marker in SERIES:
            points = sorted(
                (int(r["case_id"].split("-")[1]), r) for r in rows
                if r["case_id"].startswith(experiment) and r["condition"] == condition)
            x = [p[0] for p in points]
            # E mixes hits and misses, so its median is a time no request took.
            statistic = "mean_ttft_ms" if experiment == "E" else "median_ttft_ms"
            y = [float(p[1][statistic]) for p in points]
            low = [float(p[1]["p25_ttft_ms"]) for p in points]
            high = [float(p[1]["p75_ttft_ms"]) for p in points]
            if experiment != "E":
                axis.fill_between(x, low, high, color=color, alpha=0.15, linewidth=0)
            axis.plot(x, y, color=color, marker=marker, markersize=7, linewidth=2,
                      markeredgecolor=SURFACE, label=label)
            axis.annotate("%.0f" % y[-1], (x[-1], y[-1]), textcoords="offset points",
                          xytext=(6, 4), color=INK, fontsize=9)
        axis.set_xticks(x)
        axis.set_xlabel(xlabel)
        axis.set_title(title, color=INK, fontsize=11, loc="left")
        axis.set_facecolor(SURFACE)
        axis.grid(axis="y", color=GRID, linewidth=0.8)
        axis.spines[["top", "right"]].set_visible(False)
    axes[0].set_ylabel("Time to first token, ms")
    axes[0].set_ylim(bottom=0)
    axes[0].legend(frameon=False)
    figure.suptitle("Prefix reuse and time to first token: %s, %s, one request at a time"
                    % (manifest["engine"], manifest["model"]["id"].split("/")[-1]),
                    x=0.01, ha="left", fontsize=12)
    figure.tight_layout()
    figure.savefig(out / "ttft_vs_prefix.png", dpi=160, facecolor=SURFACE)
    print(out / "ttft_vs_prefix.png")


if __name__ == "__main__":
    main()
