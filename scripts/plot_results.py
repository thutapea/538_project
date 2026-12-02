#!/usr/bin/env python3
"""Aggregate results/raw/results.jsonl into tables and figures.

  python scripts/plot_results.py [--raw results/raw] [--out results]

Writes:
  results/summary_train.csv, results/summary_encode.csv  (median/min/max/n/CV per setting)
  results/RESULTS.md                                     (markdown tables for the report)
  results/figures/*.png                                  (plots)
Each setting is summarized by the median of its repetitions; error bars show
the min-max range across repetitions.
"""
import argparse
import csv
import json
import statistics
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

# Reference categorical palette (fixed order; color follows the design).
DESIGN_STYLE = {
    "rescan": ("#2a78d6", "o", "Full rescan (baseline)"),
    "incremental-scan": ("#eb6834", "s", "Incremental + scan selector"),
    "incremental-lazy": ("#1baf7a", "^", "Incremental + lazy heap"),
    "incremental-indexed": ("#eda100", "D", "Incremental + indexed heap"),
}
ENCODER_STYLE = {
    "naive": ("#2a78d6", "o", "Naive encoder (baseline)"),
    "heap": ("#eb6834", "s", "Heap encoder"),
}
INK, INK2, GRID = "#0b0b0b", "#52514e", "#e4e3df"
DATASET_LABEL = {"wiki": "Wikipedia XML (enwik)", "code": "Linux C source",
                 "synth_r00": "Synthetic, 0% repeated", "synth_r50": "Synthetic, 50% repeated",
                 "synth_r90": "Synthetic, 90% repeated"}
SHORT_LABEL = {"wiki": "Wikipedia\nXML", "code": "Linux C\nsource", "synth_r00": "Synthetic\n0% rep.",
               "synth_r50": "Synthetic\n50% rep.", "synth_r90": "Synthetic\n90% rep."}


def style_axes(ax):
    ax.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(INK2)
    ax.tick_params(colors=INK2, labelsize=9)
    ax.xaxis.label.set_color(INK)
    ax.yaxis.label.set_color(INK)
    ax.title.set_color(INK)


def design_of(row):
    return "rescan" if row["trainer"] == "rescan" else f"incremental-{row['selector']}"


def load(raw_dir):
    rows = []
    path = raw_dir / "results.jsonl"
    for line in path.read_text().splitlines():
        r = json.loads(line)
        if r.get("status") == "ok":
            rows.append(r)
    return rows


def agg(values):
    values = [v for v in values if v is not None]
    if not values:
        return None
    med = statistics.median(values)
    mean = statistics.fmean(values)
    sd = statistics.stdev(values) if len(values) > 1 else 0.0
    return {"median": med, "min": min(values), "max": max(values), "n": len(values),
            "cv": sd / mean if mean else 0.0}


def summarize(rows):
    train = defaultdict(list)
    enc = defaultdict(list)
    for r in rows:
        if r["kind"] == "train":
            k = (r.get("tag", ""), r["dataset"], r["size_mb"], r["vocab"], r["chunk_len"], design_of(r))
            train[k].append(r)
        else:
            k = (r.get("tag", ""), r["model"], r["dataset"], r["size_mb"], r["chunk_len"], r["encoder"])
            enc[k].append(r)
    return train, enc


def write_csvs(train, enc, out):
    with open(out / "summary_train.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["tag", "dataset", "size_mb", "vocab", "chunk_len", "design", "n",
                    "train_s_median", "train_s_min", "train_s_max", "train_s_cv",
                    "init_s_median", "merge_s_median", "peak_rss_mib_median",
                    "heap_ops_median", "stale_pops_median", "count_updates_median",
                    "tokens_per_byte", "merges", "time_limit_hit", "fingerprint"])
        for k in sorted(train, key=str):
            rs = train[k]
            t = agg([r["train_ms"] / 1000 for r in rs])
            w.writerow(list(k[:5]) + [k[5], t["n"], f"{t['median']:.4f}", f"{t['min']:.4f}",
                       f"{t['max']:.4f}", f"{t['cv']:.3f}",
                       f"{agg([r['init_ms'] / 1000 for r in rs])['median']:.4f}",
                       f"{agg([r['merge_ms'] / 1000 for r in rs])['median']:.4f}",
                       f"{agg([r['peak_rss_kib'] / 1024 for r in rs])['median']:.1f}",
                       int(agg([r['heap_ops'] for r in rs])['median']),
                       int(agg([r['heap_stale_pops'] for r in rs])['median']),
                       int(agg([r['count_updates'] for r in rs])['median']),
                       f"{rs[0]['tokens_per_byte']:.4f}", rs[0]["merges"],
                       any(r["time_limit_hit"] for r in rs), rs[0]["model_fingerprint"]])
    with open(out / "summary_encode.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["tag", "model", "dataset", "size_mb", "chunk_len", "encoder", "vocab", "n",
                    "encode_s_median", "encode_s_min", "encode_s_max", "encode_s_cv",
                    "mb_per_s_median", "tokens_per_byte", "heap_ops_median",
                    "rank_lookups_median", "peak_rss_mib_median", "time_limit_hit", "token_hash"])
        for k in sorted(enc, key=str):
            rs = enc[k]
            t = agg([r["encode_ms"] / 1000 for r in rs])
            w.writerow(list(k) + [rs[0]["vocab"], t["n"], f"{t['median']:.4f}", f"{t['min']:.4f}",
                       f"{t['max']:.4f}", f"{t['cv']:.3f}",
                       f"{agg([r['mb_per_s'] for r in rs])['median']:.3f}",
                       f"{rs[0]['tokens_per_byte']:.4f}",
                       int(agg([r['heap_pushes'] + r['heap_pops'] for r in rs])['median']),
                       int(agg([r['rank_lookups'] for r in rs])['median']),
                       f"{agg([r['peak_rss_kib'] / 1024 for r in rs])['median']:.1f}",
                       any(r["time_limit_hit"] for r in rs), rs[0]["token_hash"]])


def series_plot(ax, points, style, label_key, logx=True, logy=True):
    """points: {series: [(x, [values...]), ...]} -> median line + min-max bars."""
    for name in style:
        if name not in points:
            continue
        pts = sorted(points[name])
        xs = [p[0] for p in pts]
        a = [agg(p[1]) for p in pts]
        med = [s["median"] for s in a]
        lo = [s["median"] - s["min"] for s in a]
        hi = [s["max"] - s["median"] for s in a]
        color, marker, label = style[name]
        ax.errorbar(xs, med, yerr=[lo, hi], color=color, marker=marker, markersize=6,
                    linewidth=2, capsize=3, elinewidth=1.2, label=label,
                    markeredgecolor="white", markeredgewidth=0.8)
    if logx:
        ax.set_xscale("log")
    if logy:
        ax.set_yscale("log")
    style_axes(ax)


def fig_train_scale(train, figs):
    datasets = sorted({k[1] for k in train if k[0] == "" and k[4] == 4096 and k[2] in (1, 10, 100)
                       and len({kk[2] for kk in train if kk[1] == k[1] and kk[0] == ""}) >= 3})
    vocabs = [1000, 5000, 20000]
    if not datasets:
        return []
    made = []
    for metric, ylabel, fname, fn in (
            ("time", "Training time (s, log)", "train_time_vs_size.png", lambda r: r["train_ms"] / 1000),
            ("mem", "Peak memory (MiB, log)", "train_memory_vs_size.png",
             lambda r: r["peak_rss_kib"] / 1024)):
        fig, axes = plt.subplots(len(datasets), 3, figsize=(13, 3.8 * len(datasets)),
                                 squeeze=False, sharey="row")
        for i, ds in enumerate(datasets):
            for j, v in enumerate(vocabs):
                ax = axes[i][j]
                pts = defaultdict(list)
                capped = []
                for k, rs in train.items():
                    if k[0] == "" and k[1] == ds and k[3] == v and k[4] == 4096:
                        pts[k[5]].append((k[2], [fn(r) for r in rs]))
                        if metric == "time" and any(r["time_limit_hit"] for r in rs):
                            done = statistics.median(r["merges"] for r in rs)
                            capped.append((k[5], k[2], agg([fn(r) for r in rs])["median"],
                                           done, v - 256))
                series_plot(ax, pts, DESIGN_STYLE, "design")
                for name, x, y, done, want in capped:
                    # A capped run is a lower bound, not a measurement: hollow marker + arrow.
                    color, marker, _ = DESIGN_STYLE[name]
                    ax.plot([x], [y], marker=marker, markersize=9, color="white",
                            markeredgecolor=color, markeredgewidth=2, zorder=5)
                    ax.annotate(f"stopped at 4 h cap\n{done / 1000:.1f}k of {want / 1000:.1f}k merges",
                                xy=(x, y), xytext=(-6, -52), textcoords="offset points",
                                ha="right", fontsize=8, color=INK2,
                                arrowprops=dict(arrowstyle="-", color=INK2, lw=0.8))
                ax.set_title(f"{DATASET_LABEL.get(ds, ds)} - vocab {v // 1000}k", fontsize=10)
                ax.set_xlabel("Training corpus (MB, log)")
                if j == 0:
                    ax.set_ylabel(ylabel)
        handles, labels = axes[0][0].get_legend_handles_labels()
        fig.legend(handles, labels, loc="upper center", ncol=4, frameon=False, fontsize=9)
        fig.tight_layout(rect=(0, 0, 1, 0.95 if len(datasets) == 1 else 0.97))
        fig.savefig(figs / fname, dpi=150)
        plt.close(fig)
        made.append(fname)
    return made


def fig_heap_ops(train, figs):
    pts = defaultdict(list)
    stale = defaultdict(list)
    for k, rs in train.items():
        if k[0] == "" and k[1] == "wiki" and k[3] == 20000 and k[4] == 4096 and k[5] in (
                "incremental-lazy", "incremental-indexed"):
            pts[k[5]].append((k[2], [r["heap_ops"] / max(1, r["merges"]) for r in rs]))
            if k[5] == "incremental-lazy":
                stale[k[5]].append((k[2], [r["heap_stale_pops"] / max(1, r["heap_ops"]) for r in rs]))
    if not pts:
        return []
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.8))
    series_plot(axes[0], pts, DESIGN_STYLE, "design")
    axes[0].set_title("Heap operations per merge (wiki, vocab 20k)", fontsize=10)
    axes[0].set_xlabel("Training corpus (MB, log)")
    axes[0].set_ylabel("Heap ops / merge (log)")
    axes[0].legend(frameon=False, fontsize=9)
    series_plot(axes[1], stale, DESIGN_STYLE, "design", logy=False)
    axes[1].set_title("Lazy heap: share of operations that discard stale entries", fontsize=10)
    axes[1].set_xlabel("Training corpus (MB, log)")
    axes[1].set_ylabel("Stale pops / heap ops")
    axes[1].set_ylim(0, 1)
    fig.tight_layout()
    fig.savefig(figs / "heap_ops.png", dpi=150)
    plt.close(fig)
    return ["heap_ops.png"]


def bar_groups(ax, groups, series_style, values_fn, ylabel, logy=True):
    """groups: list of (group_label, {series: [values]})."""
    names = [s for s in series_style if any(s in g[1] for g in groups)]
    width = 0.8 / max(1, len(names))
    for si, name in enumerate(names):
        xs, meds, lo, hi = [], [], [], []
        for gi, (_, d) in enumerate(groups):
            if name not in d:
                continue
            a = agg(values_fn(d[name]))
            xs.append(gi + (si - (len(names) - 1) / 2) * width)
            meds.append(a["median"])
            lo.append(a["median"] - a["min"])
            hi.append(a["max"] - a["median"])
        color, _, label = series_style[name]
        ax.bar(xs, meds, width=width * 0.92, color=color, label=label, edgecolor="white",
               linewidth=1)
        ax.errorbar(xs, meds, yerr=[lo, hi], fmt="none", ecolor=INK2, elinewidth=1, capsize=2)
    ax.set_xticks(range(len(groups)))
    ax.set_xticklabels([g[0] for g in groups], fontsize=9)
    ax.set_ylabel(ylabel)
    if logy:
        ax.set_yscale("log")
    style_axes(ax)
    ax.grid(False, axis="x")


def fig_text_and_chunk(train, figs):
    made = []
    groups = []
    for ds in ("wiki", "code", "synth_r00", "synth_r50", "synth_r90"):
        d = {k[5]: rs for k, rs in train.items()
             if k[0] == "" and k[1] == ds and k[2] == 10 and k[3] == 5000 and k[4] == 4096}
        if d:
            groups.append((SHORT_LABEL[ds], d))
    if groups:
        fig, axes = plt.subplots(1, 2, figsize=(13, 4.2), gridspec_kw={"width_ratios": [3, 1.4]})
        bar_groups(axes[0], groups, DESIGN_STYLE, lambda rs: [r["train_ms"] / 1000 for r in rs],
                   "Training time (s, log)")
        axes[0].set_title("Training time by text type (10 MB, vocab 5k)", fontsize=10)
        tpb = [(g[0], {"rescan": g[1].get("incremental-indexed") or next(iter(g[1].values()))})
               for g in groups]
        bar_groups(axes[1], tpb, {"rescan": ("#2a78d6", "o", "tokens/byte")},
                   lambda rs: [r["tokens_per_byte"] for r in rs], "Tokens per byte (training text)",
                   logy=False)
        axes[1].set_title("Compression after 4,744 merges", fontsize=10)
        handles, labels = axes[0].get_legend_handles_labels()
        fig.legend(handles, labels, loc="upper center", ncol=4, frameon=False, fontsize=9)
        fig.tight_layout(rect=(0, 0, 1, 0.92))
        fig.savefig(figs / "text_type.png", dpi=150)
        plt.close(fig)
        made.append("text_type.png")

    pts = defaultdict(list)
    for k, rs in train.items():
        if k[0] == "" and k[1] == "wiki" and k[2] == 10 and k[3] == 5000:
            x = k[4] if k[4] else 65536  # plot "unlimited" at the right edge
            pts[k[5]].append((x, [r["train_ms"] / 1000 for r in rs]))
    if len({p[0] for v in pts.values() for p in v}) > 1:
        fig, ax = plt.subplots(figsize=(6.5, 4))
        series_plot(ax, pts, DESIGN_STYLE, "design")
        ax.set_xticks([64, 512, 4096, 65536])
        ax.set_xticklabels(["64", "512", "4096", "no cap"])
        ax.set_xlabel("Chunk length cap (bytes)")
        ax.set_ylabel("Training time (s, log)")
        ax.set_title("Training time vs chunk cap (wiki 10 MB, vocab 5k)", fontsize=10)
        ax.legend(frameon=False, fontsize=8)
        fig.tight_layout()
        fig.savefig(figs / "train_chunk_len.png", dpi=150)
        plt.close(fig)
        made.append("train_chunk_len.png")
    return made


def fig_encode(enc, figs):
    made = []
    vocabs = sorted({rs[0]["vocab"] for k, rs in enc.items() if k[0] == "" and k[2] == "wiki"
                     and k[4] == 4096})
    if vocabs:
        fig, axes = plt.subplots(1, len(vocabs), figsize=(4.3 * len(vocabs), 3.8), squeeze=False,
                                 sharey=True)
        for j, v in enumerate(vocabs):
            pts = defaultdict(list)
            for k, rs in enc.items():
                if k[0] == "" and k[2] == "wiki" and k[4] == 4096 and rs[0]["vocab"] == v:
                    pts[k[5]].append((k[3], [r["mb_per_s"] for r in rs]))
            ax = axes[0][j]
            series_plot(ax, pts, ENCODER_STYLE, "encoder", logy=True)
            ax.set_title(f"Encoding throughput - vocab {v // 1000}k", fontsize=10)
            ax.set_xlabel("Held-out text (MB, log)")
            if j == 0:
                ax.set_ylabel("Throughput (MB/s, log)")
                ax.legend(frameon=False, fontsize=9)
        fig.tight_layout()
        fig.savefig(figs / "encode_throughput.png", dpi=150)
        plt.close(fig)
        made.append("encode_throughput.png")

    pts = defaultdict(list)
    for k, rs in enc.items():
        if k[0] == "" and k[2] == "wiki" and k[3] == 10 and rs[0]["vocab"] == 5000:
            pts[k[5]].append((k[4] if k[4] else 65536, [r["mb_per_s"] for r in rs]))
    if len({p[0] for v in pts.values() for p in v}) > 1:
        fig, ax = plt.subplots(figsize=(6.5, 4))
        series_plot(ax, pts, ENCODER_STYLE, "encoder")
        ax.set_xticks([64, 512, 4096, 65536])
        ax.set_xticklabels(["64", "512", "4096", "no cap"])
        ax.set_xlabel("Chunk length cap (bytes)")
        ax.set_ylabel("Throughput (MB/s, log)")
        ax.set_title("Encoding throughput vs chunk cap (wiki 10 MB, vocab 5k)", fontsize=10)
        ax.legend(frameon=False, fontsize=9)
        fig.tight_layout()
        fig.savefig(figs / "encode_chunk_len.png", dpi=150)
        plt.close(fig)
        made.append("encode_chunk_len.png")
    return made


def md_table(header, rows):
    out = ["| " + " | ".join(header) + " |", "|" + "|".join("---" for _ in header) + "|"]
    out += ["| " + " | ".join(str(c) for c in r) + " |" for r in rows]
    return "\n".join(out)


def fmt_t(a):
    return f"{a['median']:.2f} ({a['min']:.2f}-{a['max']:.2f})"


def write_markdown(train, enc, figs_made, raw_dir, out):
    lines = ["# Results", "",
             "Generated by `scripts/plot_results.py` from `results/raw/results.jsonl`. "
             "Times are the median of n repetitions with the (min-max) range. "
             "Training time = initial build + merge loop (file read excluded).", ""]
    for envf in sorted(raw_dir.glob("environment_*.json")):
        env = json.loads(envf.read_text())
        lines += [f"**Environment ({envf.stem.split('_', 1)[1]} plan):** "
                  f"{env.get('cpu_model') or env.get('processor')}, {env.get('cpu_count')} logical CPUs, "
                  f"{env.get('ram_gb')} GB RAM, {env.get('platform')}; "
                  f"{env.get('compiler_version', '')}, build {env.get('CMAKE_BUILD_TYPE', '')} "
                  f"`{env.get('CMAKE_CXX_FLAGS_RELEASE', '')}`.", ""]
    cons = raw_dir / "consistency.json"
    if cons.exists():
        c = json.loads(cons.read_text())
        lines += [f"**Cross-design consistency:** {c['groups_checked']} groups checked, "
                  f"{len(c['mismatches'])} mismatches.", ""]

    designs = list(DESIGN_STYLE)
    for ds in sorted({k[1] for k in train if k[0] == "" and k[4] == 4096}):
        rows = []
        for size in (1, 10, 100):
            for v in (1000, 5000, 20000):
                cells = []
                for d in designs:
                    rs = train.get(("", ds, size, v, 4096, d))
                    if rs:
                        a = agg([r["train_ms"] / 1000 for r in rs])
                        if any(r["time_limit_hit"] for r in rs):
                            done = statistics.median(r["merges"] for r in rs)
                            cells.append(f">{a['min']:.0f} (4 h cap; {done:.0f}/{v - 256} merges)")
                        else:
                            cells.append(fmt_t(a))
                    else:
                        cells.append("-")
                if any(c != "-" for c in cells):
                    resc = train.get(("", ds, size, v, 4096, "rescan"))
                    idx = train.get(("", ds, size, v, 4096, "incremental-indexed"))
                    sp = "-"
                    if resc and idx:
                        ratio = (agg([r['train_ms'] for r in resc])['median']
                                 / agg([r['train_ms'] for r in idx])['median'])
                        capped_r = any(r["time_limit_hit"] for r in resc)
                        sp = f"{'>' if capped_r else ''}{ratio:.0f}x"
                    mem = (f"{agg([r['peak_rss_kib'] / 1024 for r in idx])['median']:.0f}" if idx else "-")
                    rows.append([f"{size} MB", f"{v // 1000}k"] + cells + [sp, mem])
        if rows:
            lines += [f"## Training time (s): {DATASET_LABEL.get(ds, ds)}, chunk cap 4096", "",
                      md_table(["corpus", "vocab", "rescan", "inc+scan", "inc+lazy", "inc+indexed",
                                "speedup rescan/indexed", "indexed peak MiB"], rows), ""]

    rows = []
    for k in sorted(train, key=str):
        if k[0] == "" and k[2] == 10 and k[3] == 5000:
            a = agg([r["train_ms"] / 1000 for r in train[k]])
            rows.append([DATASET_LABEL.get(k[1], k[1]), k[4] or "none", k[5], fmt_t(a),
                         f"{train[k][0]['tokens_per_byte']:.3f}",
                         int(agg([r["heap_ops"] for r in train[k]])["median"])])
    if rows:
        lines += ["## Text type, repetition and chunk cap (10 MB, vocab 5k)", "",
                  md_table(["text", "chunk cap", "design", "train s", "tokens/byte", "heap ops"],
                           rows), ""]

    rows = []
    for k in sorted(enc, key=str):
        if k[0] == "":
            a = agg([r["encode_ms"] / 1000 for r in enc[k]])
            rows.append([k[1], DATASET_LABEL.get(k[2], k[2]), f"{k[3]} MB", k[4] or "none", k[5],
                         fmt_t(a), f"{agg([r['mb_per_s'] for r in enc[k]])['median']:.2f}",
                         f"{enc[k][0]['tokens_per_byte']:.3f}",
                         "yes" if any(r["time_limit_hit"] for r in enc[k]) else ""])
    if rows:
        lines += ["## Encoding (held-out text)", "",
                  md_table(["model", "text", "size", "chunk cap", "encoder", "encode s", "MB/s",
                            "tokens/byte", "time limit"], rows), ""]

    serial = [(k, rs) for k, rs in train.items() if k[0] == "serial"]
    if serial:
        rows = []
        for k, rs in sorted(serial, key=str):
            par = train.get(("",) + k[1:])
            a = agg([r["train_ms"] / 1000 for r in rs])
            b = agg([r["train_ms"] / 1000 for r in par]) if par else None
            rows.append([k[5], fmt_t(a), fmt_t(b) if b else "-",
                         f"{b['median'] / a['median']:.2f}" if b else "-"])
        lines += ["## Interference check: serial vs parallel runs (wiki 10 MB, vocab 5k)", "",
                  md_table(["design", "serial s", "parallel s", "parallel/serial"], rows), ""]

    for f in figs_made:
        lines += [f"![{f}](figures/{f})", ""]
    (out / "RESULTS.md").write_text("\n".join(lines))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", default="results/raw")
    ap.add_argument("--out", default="results")
    args = ap.parse_args()
    raw_dir, out = Path(args.raw), Path(args.out)
    figs = out / "figures"
    figs.mkdir(parents=True, exist_ok=True)
    rows = load(raw_dir)
    train, enc = summarize(rows)
    write_csvs(train, enc, out)
    made = []
    made += fig_train_scale(train, figs)
    made += fig_heap_ops(train, figs)
    made += fig_text_and_chunk(train, figs)
    made += fig_encode(enc, figs)
    write_markdown(train, enc, made, raw_dir, out)
    print(f"{len(rows)} runs -> {out / 'RESULTS.md'}, {len(made)} figures in {figs}")


if __name__ == "__main__":
    main()
