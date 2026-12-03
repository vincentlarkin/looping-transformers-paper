"""Turn finished runs into the paper's numbers, tables and figures.

    usage: python -I src/analyze.py [--runs runs] [--out paper]

Reads every finished runs/cl-* continual run (runs/olddata-cl-* are skipped),
and the per-window losses src/fineweb_windows.py left in runs/*/fineweb160.json
if they are there, then writes:
  <out>/figures/*.pdf     figures for the paper (PNG copies alongside)
  <out>/results.tex       LaTeX table of the main condition, mean ± sd over seeds
  <out>/sweep.tex         LaTeX table of every condition
  <out>/ends.tex          LaTeX table of the losses at the end, main condition
  <out>/matchings.tex     LaTeX table of A against B under each way of matching their rates
  <out>/numbers.tex       \\newcommand macros for numbers quoted in the text
  <runs>/analysis.json    every metric for every run, and the per-condition means

Metrics for one continual run (losses are nats/token on held-out data; month i
is the i-th diff set, 0-based; L_i(k) is the loss on month i's held-out articles
after k months of training):
  fineweb_rise    forgetting: FineWeb-Edu val loss at the end minus at the start
  fineweb_rise_m3 the same after 3 of the 4 months (before a late rise that some
                  B and C seeds show in the last month)
  fineweb_end_m3, fineweb_end
                  FineWeb-Edu loss itself after 3 and 4 months (a model that
                  starts lower has further to rise, so rises alone flatter it)
  late_rise       FineWeb-Edu loss at the end minus at mid-month 4
  rewarm_share    share of the total FineWeb-Edu rise that happens in the first
                  quarter of each month (re-warm to the peak rate, then decay)
  wiki_learning   learning: mean over months of L_i(0) - L_i(4), the drop in
                  loss on held-out Wikipedia articles over the whole phase
  month_forgetting
                  mean over i < 3 of L_i(4) - L_i(i+1): change in loss on a month
                  after it was trained (negative = it kept improving)
  month_specific  mean over i < 3 of the drop in L_i during month i minus the
                  mean drop of the months not yet trained (j > i) during month i;
                  how much of the learning is specific to the month being trained
  probe_unchanged, probe_changed_gain
                  TemporalWiki probe NLL change (unchanged facts, end minus start)
                  and drop of month i's changed facts during month i
  rel_lr          continual peak rate / the arm's pretraining peak rate
  window_rise_median
                  median over the 160 FineWeb-Edu windows of each window's rise
                  (from fineweb160.json; absent if those files are missing)
"""
import argparse
import glob
import json
import math
import os
import statistics as st

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ARM_OF = {(3, 1): "A", (3, 4): "B", (12, 1): "C"}
ARM_NAME = {"A": "A: dense 3 layers", "B": "B: looped 3×4", "C": "C: dense 12 layers"}
# Validated categorical slots 1-3 (blue, orange, aqua). The contrast warning for
# orange and aqua is met with direct labels and the results table; marker and
# dash give each arm a second, color-free channel for grayscale print.
STYLE = {"A": dict(color="#257de0", marker="o", ls="-"),
         "B": dict(color="#f47230", marker="s", ls="--"),
         "C": dict(color="#00b894", marker="^", ls=":")}
TEXT, MUTED, GRID = "#1f1f1f", "#5c5c5c", "#e4e4e4"
MAIN_LR, MAIN_REPLAY = 3e-4, 0.0
CL_REPLAY_FIG = 0.25
LATE_RISE = 0.05          # a late rise above this counts as one (nats)
TEX_NAME = {k: v.replace("×", "$\\times$") for k, v in ARM_NAME.items()}
# Rate labels in the forgetting-vs-learning figure, offset per point (points) so none overlaps a line.
LABEL_OFFSET = {("A", 1e-4): (6, -13), ("A", 3e-4): (3, 7), ("A", 6e-4): (5, 6), ("A", 1e-3): (-24, 5),
                ("B", 1e-4): (6, -13), ("B", 3e-4): (8, -4), ("B", 1e-3): (6, 6),
                ("C", 1e-4): (-26, -10), ("C", 3e-4): (7, 2), ("C", 1e-3): (6, -10)}


def short_rate(lr):
    m, e = f"{lr:.1e}".split("e")
    return f"{m.removesuffix('.0')}e{int(e)}"
METRICS = ["pretrain_val", "fineweb_rise", "fineweb_rise_m3", "fineweb_end_m3", "fineweb_end",
           "late_rise", "rewarm_share", "wiki_end", "wiki_start", "wiki_learning", "month_forgetting", "month_specific",
           "probe_unchanged", "probe_changed_gain"]


def evals(path):
    recs = [json.loads(l) for l in open(os.path.join(path, "log.jsonl")) if '"eval"' in l]
    by_step = {r["step"]: r for r in recs}  # a resumed run may repeat an eval; keep the last
    return [by_step[s] for s in sorted(by_step)]


def at_month(ev, k, spm):
    return next(r for r in ev if r["step"] == k * spm)


def wiki(r, months):
    return st.mean(r[f"val_{m}"] for m in months)


def window_rise(run, init):
    """Per-window FineWeb-Edu rise (end minus start) from src/fineweb_windows.py, if it was run."""
    files = [os.path.join(p, "fineweb160.json") for p in (init, run)]
    if not all(os.path.exists(f) for f in files):
        return None
    start, end = (json.load(open(f))["losses"] for f in files)
    return [e - b for b, e in zip(start, end)]


def run_metrics(path):
    c = json.load(open(os.path.join(path, "config.json")))
    ev = evals(path)
    if not ev or not ev[-1].get("final"):
        return None
    spm, months = c["steps_per_month"], c["months"]
    p = c["pretrain"]
    first, last = ev[0], ev[-1]
    n = len(months)
    specific = []
    for i in range(n - 1):
        a, b = at_month(ev, i, spm), at_month(ev, i + 1, spm)
        own = a[f"val_{months[i]}"] - b[f"val_{months[i]}"]
        later = st.mean(a[f"val_{m}"] - b[f"val_{m}"] for m in months[i + 1:])
        specific.append(own - later)
    unchanged = [last[f"probe_{m}_unchanged"] - first[f"probe_{m}_unchanged"] for m in months]
    changed = [at_month(ev, i, spm)[f"probe_{m}_changed"] - at_month(ev, i + 1, spm)[f"probe_{m}_changed"]
               for i, m in enumerate(months)]
    return {
        "run": os.path.basename(path), "arm": ARM_OF[(p["unique"], p["loops"])], "seed": c["seed"],
        "lr": c["lr"], "pretrain_lr": p["lr"], "rel_lr": c["lr"] / p["lr"], "replay": c["replay"],
        "months": months, "steps_per_month": spm,
        "pretrain_val": first["val_fineweb"],
        "fineweb_rise": last["val_fineweb"] - first["val_fineweb"],
        "fineweb_rise_m3": at_month(ev, 3, spm)["val_fineweb"] - first["val_fineweb"],
        "fineweb_end_m3": at_month(ev, 3, spm)["val_fineweb"],
        "fineweb_end": last["val_fineweb"],
        "late_rise": last["val_fineweb"] - next(r for r in ev if r["step"] >= 3 * spm + spm // 2)["val_fineweb"],
        "rewarm_share": sum(next(r for r in ev if r["step"] > k * spm)["val_fineweb"]
                            - at_month(ev, k, spm)["val_fineweb"] for k in range(n))
                        / (last["val_fineweb"] - first["val_fineweb"]),
        "fineweb_rise_by_month": [at_month(ev, k, spm)["val_fineweb"] - first["val_fineweb"] for k in range(1, n + 1)],
        "wiki_start": wiki(first, months), "wiki_end": wiki(last, months),
        "wiki_learning": wiki(first, months) - wiki(last, months),
        "month_specific": st.mean(specific),
        "month_forgetting": st.mean(last[f"val_{m}"] - at_month(ev, i + 1, spm)[f"val_{m}"]
                                    for i, m in enumerate(months[:-1])),
        "probe_unchanged": st.mean(unchanged), "probe_changed_gain": st.mean(changed),
        "probe_changed_by_month": changed,
        "probe_range": [min(v for r in ev for k, v in r.items() if k.startswith("probe_")),
                        max(v for r in ev for k, v in r.items() if k.startswith("probe_"))],
        "resid_rms_end": last.get("resid_rms"),
        "window_rise": window_rise(path, os.path.join(os.path.dirname(path), os.path.basename(c["init"]))),
        "curve": [{"months_done": r["step"] / spm, "val_fineweb": r["val_fineweb"], "wiki": wiki(r, months)}
                  for r in ev],
    }


def agg(rows, key):
    v = [r[key] for r in rows]
    return {"mean": st.mean(v), "sd": st.stdev(v) if len(v) > 1 else 0.0, "n": len(v)}


def cond_key(r):
    return f"{r['arm']}|lr{r['lr']:g}|rp{r['replay']:g}"


def style_axes(ax, xlabel, ylabel):
    ax.set_xlabel(xlabel, color=TEXT)
    ax.set_ylabel(ylabel, color=TEXT)
    ax.grid(True, color=GRID, lw=0.6)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(MUTED)
    ax.tick_params(colors=MUTED, labelcolor=TEXT)


def mean_curve(rows, key):
    xs = [p["months_done"] for p in rows[0]["curve"]]
    ys = [[r["curve"][i][key] for r in rows] for i in range(len(xs))]
    return xs, [st.mean(y) for y in ys], [min(y) for y in ys], [max(y) for y in ys]


def plot_lines(ax, groups, key):
    ends = []
    for arm in "ABC":
        rows = groups.get(arm)
        if not rows:
            continue
        xs, m, lo, hi = mean_curve(rows, key)
        s = STYLE[arm]
        if len(rows) > 1:
            ax.fill_between(xs, lo, hi, color=s["color"], alpha=0.15, lw=0)
        ax.plot(xs, m, color=s["color"], ls=s["ls"], lw=2, marker=s["marker"], ms=5,
                markevery=[i for i, x in enumerate(xs) if x == int(x)], label=ARM_NAME[arm])
        ends.append((m[-1], arm, xs[-1]))
    ends.sort()
    span = ax.get_ylim()[1] - ax.get_ylim()[0]
    placed = []
    for y, arm, x in ends:  # nudge labels apart so they never overlap
        if placed and y - placed[-1] < 0.06 * span:
            y = placed[-1] + 0.06 * span
        placed.append(y)
        ax.annotate(arm, (x, y), xytext=(6, 0), textcoords="offset points", va="center",
                    color=TEXT, fontsize=9, annotation_clip=False)


def figures(rows, out):
    os.makedirs(os.path.join(out, "figures"), exist_ok=True)
    main = [r for r in rows if math.isclose(r["lr"], MAIN_LR) and r["replay"] == MAIN_REPLAY]
    groups = {a: [r for r in main if r["arm"] == a] for a in "ABC"}
    nseeds = max((len(v) for v in groups.values()), default=0)
    band = f"mean of {nseeds} seeds, band = min–max" if nseeds > 1 else ""

    def save(fig, name):
        fig.savefig(os.path.join(out, "figures", f"{name}.pdf"), bbox_inches="tight")
        fig.savefig(os.path.join(out, "figures", f"{name}.png"), bbox_inches="tight", dpi=200)
        plt.close(fig)

    # 1. Both losses over the continual phase, main condition.
    fig, axes = plt.subplots(1, 2, figsize=(8.4, 3.2))
    for ax, key, ylabel, title in [
            (axes[0], "val_fineweb", "FineWeb-Edu val loss", "Pretraining data (forgetting)"),
            (axes[1], "wiki", "Held-out Wikipedia loss", "New data (learning)")]:
        plot_lines(ax, groups, key)
        style_axes(ax, "Months of continual training", ylabel)
        ax.set_title(title, color=TEXT, fontsize=10, loc="left")
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, frameon=False, fontsize=8, labelcolor=TEXT, ncol=3, loc="upper center",
               bbox_to_anchor=(0.5, 1.07))
    if band:
        fig.text(0.5, -0.03, f"Peak rate $3\\times10^{{-4}}$, {band}", ha="center", color=MUTED, fontsize=8)
    fig.tight_layout()
    save(fig, "curves")

    # 2. Forgetting against learning: one line per arm through its rates (mean
    #    over seeds, bars = sd where there are several), hollow markers for replay.
    def cond_means(arm, replay):
        by = {}
        for r in rows:
            if r["arm"] == arm and r["replay"] == replay:
                by.setdefault(r["lr"], []).append(r)
        return [(lr, st.mean(x["wiki_learning"] for x in v), st.mean(x["fineweb_rise"] for x in v),
                 st.stdev(x["wiki_learning"] for x in v) if len(v) > 1 else 0,
                 st.stdev(x["fineweb_rise"] for x in v) if len(v) > 1 else 0, len(v))
                for lr, v in sorted(by.items())]
    if len({r["lr"] for r in rows if r["replay"] == 0}) > 1:
        fig, ax = plt.subplots(figsize=(4.8, 3.6))
        nmax = 1
        for arm in "ABC":
            s_ = STYLE[arm]
            pts = cond_means(arm, 0.0)
            if pts:
                nmax = max([nmax] + [p[5] for p in pts])
                ax.errorbar([p[1] for p in pts], [p[2] for p in pts], xerr=[p[3] for p in pts],
                            yerr=[p[4] for p in pts], color=s_["color"], ls=s_["ls"], lw=1.6,
                            marker=s_["marker"], ms=7, capsize=2, elinewidth=0.8, label=ARM_NAME[arm])
                for p in pts:
                    off = next((v for (a_, lr), v in LABEL_OFFSET.items() if a_ == arm and math.isclose(lr, p[0])),
                               (8, -4))
                    ax.annotate(short_rate(p[0]), (p[1], p[2]), xytext=off, textcoords="offset points",
                                color=MUTED, fontsize=7)
            for p in cond_means(arm, CL_REPLAY_FIG):
                ax.errorbar([p[1]], [p[2]], xerr=[p[3]], yerr=[p[4]], ls="none", marker=s_["marker"], ms=7,
                            mfc="white", mec=s_["color"], ecolor=s_["color"], mew=1.6, capsize=2, elinewidth=0.8)
        ax.plot([], [], ls="none", marker="o", ms=7, mfc="white", mec=MUTED, mew=1.6, label="25% replay, 3e-4")
        style_axes(ax, "Learning: drop in held-out Wikipedia loss", "Forgetting: rise in FineWeb-Edu loss")
        nmin = min(p[5] for arm in "ABC" for rp in (0.0, CL_REPLAY_FIG) for p in cond_means(arm, rp))
        seeds = f"mean of {nmax} seeds" if nmin == nmax else f"mean of {nmin}-{nmax} seeds"
        ax.set_title(f"Forgetting vs learning, peak rates labeled ({seeds})", color=TEXT, fontsize=10, loc="left")
        ax.legend(frameon=False, fontsize=8, labelcolor=TEXT)
        save(fig, "tradeoff")

    # 3. Forgetting against the continual rate relative to each arm's pretraining
    #    peak; every run a small point, seed means joined.
    norep = [r for r in rows if r["replay"] == 0]
    fig, ax = plt.subplots(figsize=(4.8, 3.4))
    for arm in "ABC":
        s = STYLE[arm]
        pts = [r for r in norep if r["arm"] == arm]
        if not pts:
            continue
        ax.plot([r["rel_lr"] for r in pts], [r["fineweb_rise"] for r in pts], ls="none", marker=s["marker"],
                ms=4, color=s["color"], alpha=0.45)
        by = {}
        for r in pts:
            by.setdefault(round(r["rel_lr"], 6), []).append(r["fineweb_rise"])
        xs = sorted(by)
        ax.plot(xs, [st.mean(by[x]) for x in xs], color=s["color"], ls=s["ls"], lw=1.8, marker=s["marker"],
                ms=7, label=ARM_NAME[arm])
    ax.set_xscale("log")
    ax.set_xticks([1 / 24, 1 / 12, 1 / 8, 1 / 4, 1 / 2, 1])
    ax.set_xticklabels(["1/24", "1/12", "1/8", "1/4", "1/2", "1"])
    ax.minorticks_off()
    ax.set_xlim(1 / 30, 1.1)
    style_axes(ax, "Continual peak rate / the arm's pretraining peak rate", "Rise in FineWeb-Edu loss")
    ax.set_title("Forgetting by relative rate (small: single runs; large: mean)", color=TEXT, fontsize=10,
                 loc="left")
    ax.legend(frameon=False, fontsize=8, labelcolor=TEXT)
    save(fig, "relative_rate")


def cell(s, digits=3):
    return f"{s['mean']:.{digits}f}" + (f" $\\pm$ {s['sd']:.{digits}f}" if s["n"] > 1 else "")


def tables(summary, out):
    cols = [("pretrain_val", "Start loss"), ("fineweb_rise_m3", "Rise, 3 mo."),
            ("fineweb_rise", "Rise, 4 mo."), ("wiki_start", "Start loss"),
            ("wiki_learning", "Drop, 4 mo.")]
    lines = ["% Generated by src/analyze.py; do not edit by hand.",
             "\\begin{tabular}{l" + "r" * len(cols) + "}", "\\toprule",
             " & \\multicolumn{3}{c}{FineWeb-Edu} & \\multicolumn{2}{c}{Held-out Wikipedia} \\\\",
             "\\cmidrule(lr){2-4} \\cmidrule(lr){5-6}",
             "Arm & " + " & ".join(c[1] for c in cols) + " \\\\", "\\midrule"]
    for arm in "ABC":
        k = f"{arm}|lr{MAIN_LR:g}|rp{MAIN_REPLAY:g}"
        if k in summary:
            lines.append(f"{TEX_NAME[arm]} & " + " & ".join(cell(summary[k][c]) for c, _ in cols) + " \\\\")
    lines += ["\\bottomrule", "\\end{tabular}", ""]
    with open(os.path.join(out, "results.tex"), "w") as f:
        f.write("\n".join(lines))

    ends = [("fineweb_end_m3", "FineWeb-Edu, 3 mo."), ("fineweb_end", "FineWeb-Edu, 4 mo."),
            ("wiki_end", "Wikipedia, 4 mo.")]
    lines = ["% Generated by src/analyze.py; do not edit by hand.",
             "\\begin{tabular}{lrrr}", "\\toprule",
             "Arm & " + " & ".join(c[1] for c in ends) + " \\\\", "\\midrule"]
    for arm in "ABC":
        k = f"{arm}|lr{MAIN_LR:g}|rp{MAIN_REPLAY:g}"
        if k in summary:
            lines.append(f"{TEX_NAME[arm]} & " + " & ".join(cell(summary[k][c]) for c, _ in ends) + " \\\\")
    lines += ["\\bottomrule", "\\end{tabular}", ""]
    with open(os.path.join(out, "ends.tex"), "w") as f:
        f.write("\n".join(lines))

    ns = {s_["fineweb_rise"]["n"] for s_ in summary.values()}
    seeds_col = len(ns) > 1  # a Seeds column only while conditions differ in their number of seeds
    lines = ["% Generated by src/analyze.py; do not edit by hand.",
             "\\begin{tabular}{lrrr" + ("c" if seeds_col else "") + "rrr}", "\\toprule",
             " & & & & " + ("& " if seeds_col else "")
             + "\\multicolumn{2}{c}{Forgetting} & \\\\",
             "\\cmidrule(lr){" + ("6-7" if seeds_col else "5-6") + "}",
             "Arm & Peak rate & Rel.\\ rate & Replay & " + ("Seeds & " if seeds_col else "")
             + "3 mo. & 4 mo. & Learning \\\\", "\\midrule"]
    prev = None
    for k, s in sorted(summary.items(), key=lambda kv: (kv[1]["arm"], kv[1]["replay"], kv[1]["lr"])):
        if prev and prev != s["arm"]:
            lines.append("\\addlinespace")
        prev = s["arm"]
        rel = s["rel_lr"]
        frac = f"1/{round(1 / rel)}" if abs(1 / rel - round(1 / rel)) < 1e-6 else f"{rel:.2f}"
        lines.append(f"{s['arm']} & ${tex_rate(s['lr'])}$ & {frac} & {s['replay']:g} & "
                     + (f"{s['fineweb_rise']['n']} & " if seeds_col else "")
                     + f"{cell(s['fineweb_rise_m3'])} & {cell(s['fineweb_rise'])} & {cell(s['wiki_learning'])} \\\\")
    lines += ["\\bottomrule", "\\end{tabular}", ""]
    with open(os.path.join(out, "sweep.tex"), "w") as f:
        f.write("\n".join(lines))


def paired(rows, a, b, lr_a=MAIN_LR, lr_b=MAIN_LR, key="fineweb_rise", replay=0.0):
    """Per-seed differences b - a (no replay unless replay is given)."""
    pick = lambda arm, lr: {r["seed"]: r[key] for r in rows
                            if r["arm"] == arm and math.isclose(r["lr"], lr) and r["replay"] == replay}
    ra, rb = pick(a, lr_a), pick(b, lr_b)
    return {s: rb[s] - ra[s] for s in sorted(set(ra) & set(rb))}


def tex_rate(lr):
    m, e = f"{lr:.1e}".split("e")
    m = m.removesuffix(".0")
    return f"10^{{{int(e)}}}" if m == "1" else f"{m}\\times10^{{{int(e)}}}"


def gpu_hours(runs_dir):
    """GPU time of the training steps of every reported run (pretraining, rate check, continual),
    from each step's logged throughput; evaluation time is not included."""
    total = 0.0
    for d in sorted(glob.glob(os.path.join(runs_dir, "*"))):
        name = os.path.basename(d)
        if not (name.startswith(("lr-", "cl-")) or name.split("-")[0] in ("A", "B", "C")):
            continue
        log, cfg = os.path.join(d, "log.jsonl"), os.path.join(d, "config.json")
        if not (os.path.exists(log) and os.path.exists(cfg)):
            continue
        bt = json.load(open(cfg))["batch_tokens"]
        steps = {}
        for line in open(log):
            r = json.loads(line)
            if "eval" not in r and r.get("tok_per_s"):
                steps[r["step"]] = bt / r["tok_per_s"]  # a resumed run may repeat a step; keep the last
        total += sum(steps.values()) / 3600
    return total


def matchings(rows, out):
    """A against B under the ways of matching their continual rates (LaTeX table)."""
    def cond(arm, lr):
        return [r for r in rows if r["arm"] == arm and math.isclose(r["lr"], lr) and r["replay"] == 0]

    def m(rs, key):
        return f"{st.mean(r[key] for r in rs):.2f}"

    best = {}
    for arm in "AB":
        lrs = sorted({r["lr"] for r in rows if r["arm"] == arm and r["replay"] == 0})
        best[arm] = max(lrs, key=lambda lr: st.mean(r["wiki_learning"] for r in cond(arm, lr)))
    spec = [("Same rate", 1e-4, 1e-4), ("Same rate", MAIN_LR, MAIN_LR),
            ("Same rate", 1e-3, 1e-3), ("Same fraction of peak", 6e-4, MAIN_LR),
            ("Same learning", MAIN_LR, 1e-4)]
    lines = ["% Generated by src/analyze.py; do not edit by hand.",
             "\\begin{tabular}{lcccccc}", "\\toprule",
             " & \\multicolumn{2}{c}{Peak rate} & \\multicolumn{2}{c}{Forgetting, 3 / 4 mo.} & Learning & "
             "B $-$ A, 4 mo. \\\\",
             "\\cmidrule(lr){2-3} \\cmidrule(lr){4-5}",
             "Matching & A & B & A & B & A / B & by seed \\\\", "\\midrule"]
    for label, la, lb in spec:
        ra, rb = cond("A", la), cond("B", lb)
        if not ra or not rb:
            continue
        if la == lb == best["A"] == best["B"]:
            label += "$^*$"
        d = paired(rows, "A", "B", la, lb)
        lines.append(f"{label} & ${tex_rate(la)}$ & ${tex_rate(lb)}$ & "
                     f"{m(ra, 'fineweb_rise_m3')} / {m(ra, 'fineweb_rise')} & "
                     f"{m(rb, 'fineweb_rise_m3')} / {m(rb, 'fineweb_rise')} & "
                     f"{m(ra, 'wiki_learning')} / {m(rb, 'wiki_learning')} & "
                     + ", ".join(signed(v) for v in d.values()).replace("-", "$-$") + " \\\\")
    lines += ["\\bottomrule", "\\end{tabular}", ""]
    with open(os.path.join(out, "matchings.tex"), "w") as f:
        f.write("\n".join(lines))


def signed(v):
    t = f"{v:+.2f}"
    return "0.00" if t in ("+0.00", "-0.00") else t


def numbers(rows, summary, out, runs_dir, extra=None):
    """LaTeX macros for every number the text quotes, so text and data stay in step."""
    macros = dict(extra or {})
    lr_word = {1e-4: "Low", 3e-4: "Main", 6e-4: "Quarter", 1e-3: "High"}
    for k, s in summary.items():
        word = next((w for lr, w in lr_word.items() if math.isclose(lr, s["lr"])), None)
        if word is None:
            continue
        tag = s["arm"] + ("Replay" if s["replay"] else word)  # e.g. \nRiseBMain, \nLearnAReplay
        for m, short in [("fineweb_rise", "Rise"), ("fineweb_rise_m3", "RiseThree"), ("wiki_learning", "Learn"),
                         ("pretrain_val", "Start"), ("wiki_start", "WikiStart")]:
            macros[f"{short}{tag}"] = f"{s[m]['mean']:.2f}"
            if s[m]["n"] > 1:
                macros[f"{short}{tag}Sd"] = f"{s[m]['sd']:.2f}"
    for name, (a, b) in {"BminusA": ("A", "B"), "CminusB": ("B", "C"), "CminusA": ("A", "C")}.items():
        for key, suffix in (("fineweb_rise", ""), ("fineweb_rise_m3", "Three")):
            d = paired(rows, a, b, key=key)
            if d:
                macros[f"Diff{name}{suffix}"] = ", ".join(signed(v) for v in d.values())
                macros[f"Diff{name}{suffix}Mean"] = f"{st.mean(d.values()):+.2f}"
    # B and C at 3e-4 against A at 6e-4: each at a quarter of its own pretraining peak
    for key, suffix in (("fineweb_rise", ""), ("fineweb_rise_m3", "Three"), ("wiki_learning", "Learn")):
        d = paired(rows, "A", "B", lr_a=6e-4, key=key)
        if d:
            macros[f"DiffBminusAQuarter{suffix}"] = ", ".join(signed(v) for v in d.values())
    for k, v in summary.items():
        if v["arm"] and math.isclose(v["lr"], MAIN_LR) and v["replay"] == 0:
            macros[f"Spec{v['arm']}"] = f"{v['month_specific']['mean']:.2f}"
            macros[f"MonthForget{v['arm']}"] = f"{v['month_forgetting']['mean']:+.3f}"
            macros[f"ProbeGain{v['arm']}"] = f"{v['probe_changed_gain']['mean']:+.3f}"
    for k, s_ in summary.items():
        word = next((w for lr, w in lr_word.items() if math.isclose(lr, s_["lr"])), None)
        if word is None:
            continue
        tag = s_["arm"] + ("Replay" if s_["replay"] else word)
        for m, short in [("fineweb_end_m3", "EndThree"), ("fineweb_end", "End"), ("wiki_end", "WikiEnd"),
                         ("late_rise", "Late")]:
            macros[f"{short}{tag}"] = f"{s_[m]['mean']:.{2 if short == 'Late' else 3}f}"
        macros[f"RewarmShare{tag}"] = f"{100 * s_['rewarm_share']['mean']:.0f}"
        macros[f"Seeds{tag}"] = str(s_["fineweb_rise"]["n"])
    for arm in "ABC":
        conds = [v for v in summary.values() if v["arm"] == arm and v["replay"] == 0]
        if conds:
            best = max(conds, key=lambda v: v["wiki_learning"]["mean"])
            macros[f"BestLr{arm}"] = f"{best['lr']:g}"
            macros[f"RiseThreeBest{arm}"] = f"{best['fineweb_rise_m3']['mean']:.2f}"
            macros[f"LearnBest{arm}"] = f"{best['wiki_learning']['mean']:.2f}"
        runs = [r for r in rows if r["arm"] == arm and r["replay"] == 0]
        macros[f"LateCount{arm}"] = f"{sum(r['late_rise'] > LATE_RISE for r in runs)} of {len(runs)}"
        late = sorted((r for r in runs if r["late_rise"] > LATE_RISE), key=lambda r: -r["late_rise"])
        if late:
            macros[f"LateMax{arm}"] = f"{late[0]['late_rise']:.2f}"
            macros[f"LateMaxSeed{arm}"] = str(late[0]["seed"])
            macros[f"LateRuns{arm}"] = ", ".join(f"seed {r['seed']} at ${tex_rate(r['lr'])}$ ({r['late_rise']:.2f})"
                                                 for r in sorted(late, key=lambda r: (r["seed"], r["lr"])))

    # Same peak rate, every condition A and B share: in how many seed pairs does B forget / learn more?
    conds = sorted({(r["lr"], r["replay"]) for r in rows if r["arm"] == "A"}
                   & {(r["lr"], r["replay"]) for r in rows if r["arm"] == "B"})
    for key, name in (("fineweb_rise", "BForgetsMore"), ("fineweb_rise_m3", "BForgetsMoreThree"),
                      ("wiki_learning", "BLearnsMore")):
        d = [v for lr, rp in conds for v in paired(rows, "A", "B", lr, lr, key, rp).values()]
        macros[f"Count{name}"] = f"{sum(v > 0 for v in d)} of {len(d)}"
    for word, lr in (("Low", 1e-4), ("High", 1e-3)):
        for name, (a, b) in {"BminusA": ("A", "B"), "CminusB": ("B", "C")}.items():
            for key, suffix in (("fineweb_rise", ""), ("fineweb_rise_m3", "Three"), ("wiki_learning", "Learn")):
                d = paired(rows, a, b, lr, lr, key)
                if d:
                    macros[f"Diff{name}{word}{suffix}"] = ", ".join(signed(v) for v in d.values())
    for name, (a, b) in {"BminusA": ("A", "B"), "CminusB": ("B", "C")}.items():
        for key, suffix in (("fineweb_rise", ""), ("wiki_learning", "Learn")):
            d = paired(rows, a, b, key=key, replay=CL_REPLAY_FIG)
            if d:
                macros[f"Diff{name}Replay{suffix}"] = ", ".join(signed(v) for v in d.values())
    # B against C by the loss itself: in how many seed pairs does C end lower on FineWeb-Edu?
    conds_bc = sorted({(r["lr"], r["replay"]) for r in rows if r["arm"] == "B"}
                      & {(r["lr"], r["replay"]) for r in rows if r["arm"] == "C"})
    for key, name, sign in (("fineweb_end", "CEndsBelowB", -1), ("wiki_end", "CWikiBelowB", -1),
                            ("fineweb_rise", "CRisesMoreThanB", 1),
                            ("fineweb_rise_m3", "CRisesMoreThanBThree", 1)):
        d = [v for lr, rp in conds_bc for v in paired(rows, "B", "C", lr, lr, key, rp).values()]
        macros[f"Count{name}"] = f"{sum(sign * v > 0 for v in d)} of {len(d)}"
    # Matched learning: B at 1e-4 against A at 3e-4 (B learns about as much as A at the main rate)
    for key, suffix in (("fineweb_rise", ""), ("fineweb_rise_m3", "Three"), ("wiki_learning", "Learn")):
        d = paired(rows, "A", "B", lr_a=MAIN_LR, lr_b=1e-4, key=key)
        if d:
            macros[f"DiffBLowMinusAMain{suffix}"] = ", ".join(signed(v) for v in d.values())
            macros[f"DiffBLowMinusAMain{suffix}Mean"] = signed(st.mean(d.values()))
    # Replay: share of the forgetting removed, per arm and seed; seeds where learning went up
    cuts, ups = [], []
    for arm in "ABC":
        main_ = {r["seed"]: r for r in rows if r["arm"] == arm and math.isclose(r["lr"], MAIN_LR) and r["replay"] == 0}
        rep = {r["seed"]: r for r in rows if r["arm"] == arm and math.isclose(r["lr"], MAIN_LR)
               and r["replay"] == CL_REPLAY_FIG}
        for sd in sorted(set(main_) & set(rep)):
            cuts.append(1 - rep[sd]["fineweb_rise"] / main_[sd]["fineweb_rise"])
            ups.append(rep[sd]["wiki_learning"] > main_[sd]["wiki_learning"])
    if cuts:
        macros["ReplayCutMin"] = f"{100 * min(cuts):.0f}"
        macros["ReplayCutMax"] = f"{100 * max(cuts):.0f}"
        macros["CountReplayLearnsMore"] = f"{sum(ups)} of {len(ups)}"
    # Late rise, window by window: each late-rise run against the seed of the same arm and rate with the
    # smallest late rise, if that seed has none. If the median window moves about as much as the mean,
    # the extra rise is spread over the windows rather than carried by a few.
    med_shift, mean_shift = [], []
    for r in sorted(rows, key=lambda r: (r["arm"], r["lr"], r["seed"])):
        if r["replay"] or r["late_rise"] <= LATE_RISE or not r.get("window_rise"):
            continue
        peers = [q for q in rows if q["arm"] == r["arm"] and math.isclose(q["lr"], r["lr"]) and q["replay"] == 0
                 and q["late_rise"] <= LATE_RISE and q.get("window_rise")]
        if not peers:
            continue
        q = min(peers, key=lambda q: q["late_rise"])
        med_shift.append(st.median(r["window_rise"]) - st.median(q["window_rise"]))
        mean_shift.append(st.mean(r["window_rise"]) - st.mean(q["window_rise"]))
        if r["arm"] == "B" and math.isclose(r["lr"], MAIN_LR):
            macros["WinMedLateB"] = f"{st.median(r['window_rise']):.2f}"
            macros["WinMedPeerB"] = f"{st.median(q['window_rise']):.2f}"
            macros["WinPeerSeedB"] = str(q["seed"])
    if med_shift:
        macros["WinPairs"] = str(len(med_shift))
        macros["WinMedShifts"] = f"{min(med_shift):.2f}\\textendash{{}}{max(med_shift):.2f}"
        macros["WinMeanShifts"] = f"{min(mean_shift):.2f}\\textendash{{}}{max(mean_shift):.2f}"
    macros["GpuDays"] = f"{gpu_hours(runs_dir) / 24:.1f}"
    lines = ["% Generated by src/analyze.py; do not edit by hand."]
    # A typeset minus sign, not a hyphen.
    # (Values that already hold math, such as rates, set their own signs.)
    lines += [f"\\newcommand{{\\n{k}}}{{{v if '$' in v else v.replace('-', '$-$')}}}"
              for k, v in sorted(macros.items())]
    with open(os.path.join(out, "numbers.tex"), "w") as f:
        f.write("\n".join(lines) + "\n")
    return macros


WORD = {1: "one", 2: "two", 3: "three", 4: "four", 5: "five", 6: "six", 7: "seven", 8: "eight"}


def span(vals, digits=2):
    """'lo--hi' (en dash), or a single value when both round the same."""
    lo, hi = f"{min(vals):.{digits}f}", f"{max(vals):.{digits}f}"
    return lo if lo == hi else f"{lo}\\textendash{{}}{hi}"


def extra_macros(runs_dir, rows, summary):
    """Macros for the numbers that come from files other than the continual-run logs: the
    pretraining configs, the rate check, the dataset counts, the overlap and loop checks and the
    optimizer test. Every result the paper states is then produced here."""
    m = {}
    J = lambda *p: json.load(open(os.path.join(runs_dir, *p)))
    # Model sizes and pretraining rates, from the pretraining runs' own configs
    for arm in "ABC":
        c = J(f"{arm}-s0", "config.json")
        m[f"Params{arm}"] = f"{c['params'] / 1e6:.1f}M"
        m[f"NonEmb{arm}"] = f"{c['non_embedding_params'] / 1e6:.1f}M"
        m[f"PretrainLr{arm}"] = f"${tex_rate(c['lr'])}$"
        if arm == "A":
            emb = c["params"] - c["non_embedding_params"]
            m["EmbA"] = f"{emb / 1e6:.1f}M"
            m["EmbShareA"] = f"{100 * emb / c['params']:.0f}"
    # TemporalWiki split: tokens per month and what the near-copy filter removed
    # (prepare_temporalwiki.py writes stats.json; a copy is kept in runs/)
    tw = J("temporalwiki-clean-stats.json")
    months = sorted(k for k in tw if k.isdigit())
    train = [tw[k]["train_tokens"] for k in months]
    val = [tw[k]["val_tokens"] for k in months]
    near = [tw[k]["train_tokens_dropped_as_val_near_duplicates"] for k in months]
    m["TrainTokRange"] = f"{min(train) / 1e6:.0f}M\\textendash{{}}{max(train) / 1e6:.0f}M"
    m["ValTokRange"] = f"{min(val) / 1e6:.1f}M\\textendash{{}}{max(val) / 1e6:.1f}M"
    m["NearDupShare"] = span([100 * n / (t + n) for n, t in zip(near, train)], 0)
    # Overlap of each held-out set with its training data (check_overlap.py)
    for name, tag in (("clean", "Clean"), ("fineweb", "Fine")):
        txt = open(os.path.join(runs_dir, f"overlap-{name}-eval160.txt")).read()
        exact = float(txt.split("exact")[1].split("%")[0])
        ngram = float(txt.split("ngram")[1].split("%")[0])
        m[f"Overlap{tag}Exact"], m[f"Overlap{tag}Ngram"] = f"{exact:.1f}", f"{ngram:.1f}"
        if name == "clean" and exact != 0:
            print(f"WARNING: {exact}% of held-out chunks appear verbatim in training; the text says none")
    # Loop probe (loop_probe.py): loss and residual RMS after each full pass, over B's seeds
    probes = [J(f) for f in sorted(os.listdir(runs_dir)) if f.startswith("loop-B-s") and f.endswith(".json")]
    for k in (1, 2, 3, 4, 5, 8):
        ends = [max((r for r in p["rows"] if r["pass"] == k), key=lambda r: r["block"]) for p in probes]
        m[f"LoopLoss{WORD[k].capitalize()}"] = span([r["loss"] for r in ends])
        if k in (1, 4):
            m[f"LoopRms{WORD[k].capitalize()}"] = f"{st.mean(r['resid_rms'] for r in ends):.2f}"
    m["LoopWindows"] = str(probes[0]["windows"])
    # Optimizer test: one short month from B-s0, AdamW state carried over vs restarted
    def test(name):
        ev = evals(os.path.join(runs_dir, f"optim-test-{name}"))
        return ev, json.load(open(os.path.join(runs_dir, f"optim-test-{name}", "config.json")))
    (carry, cfg), (fresh, _) = test("carry"), test("fresh")
    peak = max(fresh, key=lambda r: r["val_fineweb"])
    m["OptStart"] = f"{fresh[0]['val_fineweb']:.2f}"
    m["OptFreshPeak"] = f"{peak['val_fineweb']:.2f}"
    m["OptFreshPeakSteps"] = WORD[peak["step"]]
    m["OptFreshEnd"] = f"{fresh[-1]['val_fineweb']:.2f}"
    m["OptCarryEnd"] = f"{carry[-1]['val_fineweb']:.2f}"
    m["OptSteps"] = WORD[cfg["tokens_per_month"] // cfg["batch_tokens"]]
    m["OptWarmup"] = WORD[cfg["warmup"]]
    # Rounded comparisons the text makes in words
    main = {a: summary[f"{a}|lr{MAIN_LR:g}|rp0"] for a in "ABC"}
    m["CStartsLower"] = f"{st.mean([main['B']['pretrain_val']['mean'] - main['C']['pretrain_val']['mean'], main['B']['wiki_start']['mean'] - main['C']['wiki_start']['mean']]):.1f}"
    m["PretrainGainBA"] = f"{main['A']['pretrain_val']['mean'] - main['B']['pretrain_val']['mean']:.2f}"
    rep = [v["fineweb_rise"]["mean"] for v in summary.values() if v["replay"] == CL_REPLAY_FIG]
    m["ReplayAbout"] = f"{st.mean(rep):.1f}"
    m["LateThreshold"] = f"{LATE_RISE:.2f}"
    # Fact probes (appendix): range of every probe loss, and the drop on a month's changed facts
    m["ProbeLo"] = f"{min(r['probe_range'][0] for r in rows):.1f}"
    m["ProbeHi"] = f"{max(r['probe_range'][1] for r in rows):.1f}"
    m["ProbeGainMax"] = f"{max(v['probe_changed_gain']['mean'] for v in summary.values()):.2f}"
    m["ProbeSwing"] = f"{max(abs(g) for r in rows for g in r['probe_changed_by_month']):.2f}"
    return m


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", default="runs")
    ap.add_argument("--out", default="paper")
    a = ap.parse_args()
    rows = [m for p in sorted(glob.glob(os.path.join(a.runs, "cl-*"))) if (m := run_metrics(p))]
    groups = {}
    for r in rows:
        groups.setdefault(cond_key(r), []).append(r)
    summary = {k: {m: agg(v, m) for m in METRICS}
               | {"seeds": sorted(r["seed"] for r in v), "arm": v[0]["arm"], "lr": v[0]["lr"],
                  "rel_lr": v[0]["rel_lr"], "replay": v[0]["replay"]}
               for k, v in sorted(groups.items())}
    for k, s in summary.items():
        print(f"{k:22s} seeds {s['seeds']}  rel {s['rel_lr']:.3f}  "
              + "  ".join(f"{m} {s[m]['mean']:+.3f}" for m in METRICS[1:]))
    if rows:
        os.makedirs(a.out, exist_ok=True)
        figures(rows, a.out)
        tables(summary, a.out)
        matchings(rows, a.out)
        macros = numbers(rows, summary, a.out, a.runs, extra_macros(a.runs, rows, summary))
        for name in ("BminusA", "CminusB", "CminusA"):
            if f"Diff{name}" in macros:
                print(f"paired {name} at 3e-4: {macros[f'Diff{name}']}")
    with open(os.path.join(a.runs, "analysis.json"), "w") as f:
        json.dump({"runs": [{k: v for k, v in r.items() if k not in ("curve", "window_rise", "probe_changed_by_month")}
                            | ({"window_rise_median": st.median(r["window_rise"])} if r.get("window_rise") else {})
                            for r in rows], "summary": summary},
                  f, indent=2)
    print(f"{len(rows)} finished continual runs")


if __name__ == "__main__":
    main()
