"""Figures from bench.csv + roofline.json (docs/SPEC.md §6)."""
import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402

from experiments import registry  # noqa: E402
from experiments.common import attention_flops, flash_bytes_ideal, naive_bytes  # noqa: E402

COLORS = {key: f"C{i}" for i, (key, _, _) in enumerate(registry.SPECS)}
STATUS_MARKERS = {"oom": dict(marker="x", s=60), "unavailable": dict(marker="o", s=50, facecolors="none")}
NAIVE_TRAFFIC = {"naive", "sdpa_math"}
ROOFLINE_TS = {2048, 4096, 8192}
DPI = 150
VS_T_FIGSIZE = (14, 5)
ROOFLINE_FIGSIZE = (8, 6)


def _color(key):
    return COLORS.get(key, "grey")


def _impl_order(df):
    known = [k for k, _, _ in registry.SPECS if k in set(df["impl"])]
    return known + sorted(set(df["impl"]) - set(known))


def _legend_handles(impls, with_status=True):
    handles = [Line2D([], [], color=_color(k), marker=".", label=k) for k in impls]
    if with_status:
        handles += [
            Line2D([], [], ls="", marker="x", color="k", label="oom (at bottom edge)"),
            Line2D([], [], ls="", marker="o", mfc="none", color="k", label="unavailable (at bottom edge)"),
        ]
    return handles


def _vs_T_figure(df, column, ylabel, title, hline=None):
    impls = _impl_order(df)
    fig, axes = plt.subplots(1, 2, figsize=VS_T_FIGSIZE, sharey=True, layout="constrained")
    for ax, causal in zip(axes, [False, True]):
        sub = df[df["causal"] == causal]
        for i, key in enumerate(impls):
            rows = sub[sub["impl"] == key]
            ok = rows[rows["status"] == "ok"].sort_values("T")
            if len(ok):
                ax.plot(ok["T"], ok[column], marker=".", color=_color(key))
            for status, style in STATUS_MARKERS.items():
                hit = rows[rows["status"] == status]
                if len(hit):
                    # x in data coords, y near the bottom edge; per-impl offset so markers at one T don't hide each other.
                    ax.scatter(hit["T"], [0.03 + 0.03 * i] * len(hit), color=_color(key), clip_on=False,
                               transform=ax.get_xaxis_transform(), zorder=3, **style)
        if hline is not None:
            ax.axhline(hline, ls="--", color="k", lw=1)
            ax.text(0.01, hline, f" GPU total {hline:.0f} MiB", transform=ax.get_yaxis_transform(),
                    va="bottom", fontsize=8)
        ax.set_xscale("log", base=2)
        # Status markers use an axes-y transform, so autoscale ignores them: span every row's T explicitly.
        ax.set_xlim(df["T"].min() / 2**0.25, df["T"].max() * 2**0.25)
        ax.set_yscale("log")
        ax.set_xlabel("sequence length T (tokens)")
        ax.set_title(f"{title}, {'causal' if causal else 'non-causal'}")
        ax.grid(True, which="both", alpha=0.3)
    axes[0].set_ylabel(ylabel)
    fig.legend(handles=_legend_handles(impls), fontsize=8, loc="outside right upper")
    return fig


def roofline_points(df):
    """[(impl, T, intensity FLOP/byte, TFLOP/s)] for every ok non-causal row with T in ROOFLINE_TS.

    df["causal"] must be bool. FLOPs are the non-causal count; bytes are naive_bytes for NAIVE_TRAFFIC,
    flash_bytes_ideal for every other impl.
    """
    pts = df[(df["status"] == "ok") & ~df["causal"] & df["T"].isin(ROOFLINE_TS)]
    out = []
    for r in pts.itertuples():
        B, H, T, D = int(r.B), int(r.H), int(r.T), int(r.D)
        nbytes = (naive_bytes if r.impl in NAIVE_TRAFFIC else flash_bytes_ideal)(B, H, T, D)
        out.append((r.impl, T, attention_flops(B, H, T, D, False) / nbytes, float(r.tflops)))
    return out


def _roofline_figure(df, roof):
    gbs, peak = roof["bandwidth_gbs"], roof["matmul_tflops"]
    ridge = peak * 1e3 / gbs
    pts = roofline_points(df)
    xs = [x for _, _, x, _ in pts]

    lo, hi = min(xs + [ridge]) / 8, max(xs + [ridge]) * 8
    ai = [lo * (hi / lo) ** (i / 200) for i in range(201)]
    fig, ax = plt.subplots(figsize=ROOFLINE_FIGSIZE)
    ax.plot(ai, [min(gbs * a / 1e3, peak) for a in ai], color="k", lw=2)
    ax.scatter([ridge], [peak], color="k", marker="D", zorder=5)
    ax.annotate(f"ridge {ridge:.0f} FLOP/byte\n{gbs:.0f} GB/s, {peak:.1f} TFLOP/s", (ridge, peak),
                textcoords="offset points", xytext=(8, -30), fontsize=8)
    top = {}  # one T label per x position (impls sharing a byte formula share x), at the highest point
    for key, T, x, y in pts:
        ax.scatter([x], [y], color=_color(key), zorder=5)
        top[(T, x)] = max(y, top.get((T, x), y))
    for (T, x), y in top.items():
        ax.annotate(f"T={T}", (x, y), textcoords="offset points", xytext=(4, 4), fontsize=7)
    ax.text(0.02, 0.98,
            "x = FLOPs / bytes, with bytes a lower bound on traffic,\n"
            "so each x is an upper bound on true intensity:\n"
            "  naive, sdpa_math: naive_bytes\n"
            "  others: flash_bytes_ideal; real flash traffic is above\n"
            "  the ideal count, so true intensity is lower (further left)",
            transform=ax.transAxes, va="top", fontsize=8, zorder=1,  # under the data
            bbox=dict(boxstyle="round", fc="white", ec="0.7"))
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("arithmetic intensity (FLOP/byte)")
    ax.set_ylabel("throughput (TFLOP/s)")
    ax.set_title(f"Roofline, non-causal, T in {sorted(ROOFLINE_TS)}")
    ax.grid(True, which="both", alpha=0.3)
    shown = [k for k in _impl_order(df) if k in {p[0] for p in pts}]
    if shown:
        ax.legend(handles=_legend_handles(shown, with_status=False), fontsize=8, loc="lower right")
    fig.tight_layout()
    return fig


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Plot bench.csv and roofline.json.")
    p.add_argument("--results-dir", default="results")
    p.add_argument("--roofline", default="results/roofline.json")
    args = p.parse_args(argv)

    rdir = Path(args.results_dir)
    df = pd.read_csv(rdir / "bench.csv")
    df["causal"] = df["causal"].astype(str) == "True"
    roof = json.loads(Path(args.roofline).read_text(encoding="utf-8"))
    env_path = rdir / "env.json"
    total = json.loads(env_path.read_text(encoding="utf-8"))["gpu_total_mem_mb"] if env_path.exists() else None

    figs = {
        "time_vs_T.png": _vs_T_figure(df, "ms", "time per forward (ms)", "Time"),
        "memory_vs_T.png": _vs_T_figure(df, "peak_mem_mb", "peak allocated memory (MiB)", "Memory", total),
        "roofline.png": _roofline_figure(df, roof),
    }
    for name, fig in figs.items():
        fig.savefig(rdir / name, dpi=DPI)
        plt.close(fig)
        print(rdir / name)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
