"""Turn finished runs into the paper's numbers, tables and figures.

    usage: python -I src/analyze.py [--runs runs] [--out paper]

Reads every finished runs/cl-* continual run (runs/olddata-cl-* are skipped),
then writes:
  <out>/figures/*.pdf     figures for the paper (PNG copies alongside)
  <out>/results.tex       LaTeX table of the main condition, mean ± sd over seeds
  <out>/sweep.tex         LaTeX table of every condition
  <out>/numbers.tex       \\newcommand macros for numbers quoted in the text
  <runs>/analysis.json    every metric for every run, and the per-condition means

Metrics for one continual run (losses are nats/token on held-out data; month i
is the i-th diff set, 0-based; L_i(k) is the loss on month i's held-out articles
after k months of training):
  fineweb_rise    forgetting: FineWeb-Edu val loss at the end minus at the start
  fineweb_rise_m3 the same after 3 of the 4 months (before a late rise that some
                  B and C seeds show in the last month)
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
TEX_NAME = {k: v.replace("×", "$\\times$") for k, v in ARM_NAME.items()}
LABEL_OFFSET = {"A": (-36, -3), "B": (8, -3), "C": (6, -10)}
METRICS = ["pretrain_val", "fineweb_rise", "fineweb_rise_m3", "wiki_start", "wiki_learning", "month_forgetting", "month_specific",
           "probe_unchanged", "probe_changed_gain"]


def evals(path):
    recs = [json.loads(l) for l in open(os.path.join(path, "log.jsonl")) if '"eval"' in l]
    by_step = {r["step"]: r for r in recs}  # a resumed run may repeat an eval; keep the last
    return [by_step[s] for s in sorted(by_step)]


def at_month(ev, k, spm):
    return next(r for r in ev if r["step"] == k * spm)


def wiki(r, months):
    return st.mean(r[f"val_{m}"] for m in months)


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
        "fineweb_rise_by_month": [at_month(ev, k, spm)["val_fineweb"] - first["val_fineweb"] for k in range(1, n + 1)],
        "wiki_start": wiki(first, months), "wiki_end": wiki(last, months),
        "wiki_learning": wiki(first, months) - wiki(last, months),
        "month_specific": st.mean(specific),
        "month_forgetting": st.mean(last[f"val_{m}"] - at_month(ev, i + 1, spm)[f"val_{m}"]
                                    for i, m in enumerate(months[:-1])),
        "probe_unchanged": st.mean(unchanged), "probe_changed_gain": st.mean(changed),
        "resid_rms_end": last.get("resid_rms"),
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

    # 2. Forgetting against learning, seed 0: one line per arm through its rates,
    #    hollow markers for replay.
    sweep = [r for r in rows if r["seed"] == 0]
    if len({r["lr"] for r in sweep}) > 1:
        fig, ax = plt.subplots(figsize=(4.8, 3.6))
        for arm in "ABC":
            s = STYLE[arm]
            pts = sorted((r for r in sweep if r["arm"] == arm and r["replay"] == 0), key=lambda r: r["lr"])
            if pts:
                ax.plot([r["wiki_learning"] for r in pts], [r["fineweb_rise"] for r in pts], color=s["color"],
                        ls=s["ls"], lw=1.6, marker=s["marker"], ms=7, label=ARM_NAME[arm])
                for r in pts:
                    ax.annotate(f"{r['lr']:g}", (r["wiki_learning"], r["fineweb_rise"]), xytext=LABEL_OFFSET[arm],
                                textcoords="offset points", color=MUTED, fontsize=7)
            for r in (r for r in sweep if r["arm"] == arm and r["replay"] > 0):
                ax.plot([r["wiki_learning"]], [r["fineweb_rise"]], ls="none", marker=s["marker"], ms=7,
                        mfc="white", mec=s["color"], mew=1.6)
        ax.plot([], [], ls="none", marker="o", ms=7, mfc="white", mec=MUTED, mew=1.6, label="25% replay, 3e-4")
        style_axes(ax, "Learning: drop in held-out Wikipedia loss", "Forgetting: rise in FineWeb-Edu loss")
        ax.set_title("Forgetting vs learning, peak rates labeled (seed 0)", color=TEXT, fontsize=10, loc="left")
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

    lines = ["% Generated by src/analyze.py; do not edit by hand.",
             "\\begin{tabular}{lrrrcrr}", "\\toprule",
             "Arm & Peak rate & Rel.\\ rate & Replay & Seeds & Forgetting & Learning \\\\", "\\midrule"]
    prev = None
    for k, s in sorted(summary.items(), key=lambda kv: (kv[1]["arm"], kv[1]["replay"], kv[1]["lr"])):
        if prev and prev != s["arm"]:
            lines.append("\\addlinespace")
        prev = s["arm"]
        rel = s["rel_lr"]
        frac = f"1/{round(1 / rel)}" if abs(1 / rel - round(1 / rel)) < 1e-6 else f"{rel:.2f}"
        lines.append(f"{s['arm']} & {s['lr']:g} & {frac} & {s['replay']:g} & {s['fineweb_rise']['n']} & "
                     f"{cell(s['fineweb_rise'])} & {cell(s['wiki_learning'])} \\\\")
    lines += ["\\bottomrule", "\\end{tabular}", ""]
    with open(os.path.join(out, "sweep.tex"), "w") as f:
        f.write("\n".join(lines))


def paired(rows, a, b, lr_a=MAIN_LR, lr_b=MAIN_LR, key="fineweb_rise"):
    """Per-seed differences b - a for runs with no replay."""
    pick = lambda arm, lr: {r["seed"]: r[key] for r in rows
                            if r["arm"] == arm and math.isclose(r["lr"], lr) and r["replay"] == 0}
    ra, rb = pick(a, lr_a), pick(b, lr_b)
    return {s: rb[s] - ra[s] for s in sorted(set(ra) & set(rb))}


def signed(v):
    t = f"{v:+.2f}"
    return "0.00" if t in ("+0.00", "-0.00") else t


def numbers(rows, summary, out):
    """LaTeX macros for every number the text quotes, so text and data stay in step."""
    macros = {}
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
    lines = ["% Generated by src/analyze.py; do not edit by hand."]
    # A typeset minus sign, not a hyphen.
    lines += [f"\\newcommand{{\\n{k}}}{{{v.replace('-', '$-$')}}}" for k, v in sorted(macros.items())]
    with open(os.path.join(out, "numbers.tex"), "w") as f:
        f.write("\n".join(lines) + "\n")
    return macros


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
        macros = numbers(rows, summary, a.out)
        for name in ("BminusA", "CminusB", "CminusA"):
            if f"Diff{name}" in macros:
                print(f"paired {name} at 3e-4: {macros[f'Diff{name}']}")
    with open(os.path.join(a.runs, "analysis.json"), "w") as f:
        json.dump({"runs": [{k: v for k, v in r.items() if k != "curve"} for r in rows], "summary": summary},
                  f, indent=2)
    print(f"{len(rows)} finished continual runs")


if __name__ == "__main__":
    main()
