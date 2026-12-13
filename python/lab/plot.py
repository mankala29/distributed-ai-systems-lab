"""Chart one run: TTFT for experiments B and E, or the capacity-pressure test.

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


def eviction(out):
    with (out / "eviction_results.csv").open() as handle:
        rows = list(csv.DictReader(handle))
    config = json.loads((out / "manifest.json").read_text())["config"]
    with (out / "events.jsonl").open() as handle:
        prime = next(e for e in map(json.loads, handle) if e["phase"] == "prime")
    # Room left for other requests once the guide's full blocks are stored.
    block = config["block_size"]
    bytes_per_token = 114688  # Qwen3-0.6B, see lab.kv_memory
    capacity = config["kv_cache_bytes"] // (bytes_per_token * block) * block
    full_at = capacity - prime["prompt_tokens"] // block * block

    plt.rcParams.update({"font.size": 11, "text.color": INK, "axes.labelcolor": MUTED,
                         "xtick.color": MUTED, "ytick.color": MUTED, "axes.edgecolor": GRID})
    figure, axes = plt.subplots(1, 2, figsize=(11, 5), sharey=True, facecolor=SURFACE)
    stories = (("reused", "Guide kept in use", "Someone keeps asking for it", "#eb6834", "s"),
               ("idle", "Guide left alone", "Nobody asks for it again", "#2a78d6", "o"))
    for axis, (condition, title, subtitle, color, marker) in zip(axes, stories):
        points = [r for r in rows if r["condition"] == condition]
        x = [int(r["unrelated_tokens"]) for r in points]
        y = [float(r["median_ttft_ms"]) for r in points]
        axis.plot(x, y, color=color, marker=marker, markersize=7, linewidth=2,
                  markeredgecolor=SURFACE)
        # Say what the wait means at the start and end of each story.
        for i, align, dx in ((0, "left", -4), (-1, "right", 4)):
            cached = int(float(points[i]["median_cached_tokens"]))
            state = "guide cached" if cached else "guide gone"
            axis.annotate("%.0f ms\n%s" % (y[i], state), (x[i], y[i]),
                          textcoords="offset points", xytext=(dx, 10), ha=align,
                          color=INK, fontsize=10)
        axis.axvline(full_at, color=MUTED, linewidth=1, linestyle=(0, (4, 3)), zorder=1)
        axis.annotate("cache is full\nfrom here", (full_at, 0.55),
                      xycoords=("data", "axes fraction"), textcoords="offset points",
                      xytext=(-7, 0), ha="right", color=MUTED, fontsize=10)
        axis.xaxis.set_major_formatter("{x:,.0f}")
        axis.set_xlabel("Other requests' tokens since the guide was cached")
        axis.set_title(title, color=INK, fontsize=13, loc="left", pad=24)
        axis.text(0, 1.02, subtitle, transform=axis.transAxes, color=MUTED, fontsize=11)
        axis.set_facecolor(SURFACE)
        axis.grid(axis="y", color=GRID, linewidth=0.8)
        axis.spines[["top", "right"]].set_visible(False)
    axes[0].set_ylim(0, 560)
    axes[0].set_ylabel("Wait for the answer to start, ms (lower is better)")
    figure.suptitle("Same cache, same other traffic: does your guide survive?",
                    x=0.01, ha="left", fontsize=15)
    figure.text(0.01, 0.015, "Two separate runs, each starting with an empty cache. "
                "1,024-token guide, one request at a time, median of 5 runs.",
                color=MUTED, fontsize=9)
    figure.tight_layout(rect=(0, 0.04, 1, 0.97), w_pad=3)
    figure.savefig(out / "eviction.png", dpi=160, facecolor=SURFACE)
    print(out / "eviction.png")


def main():
    out = Path(sys.argv[1])
    if (out / "eviction_results.csv").exists():
        return eviction(out)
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
