"""Run every training job of the study one after another, in the foreground.

    usage: .venv/bin/python -I src/run_queue.py [--dry-run]

(Not named queue.py: torch.compile's worker processes inherit sys.path, and a
src/queue.py there shadows the standard library's queue module.)

Safe to rerun at any time: finished runs are skipped and stopped runs resume
from their checkpoint. Stopping a run (SIGTERM) ends the queue cleanly; a
crash ends it with exit code 1.

Order (seed 0 end to end first, so a complete first result comes early):
1. Learning-rate check: every arm at 3e-4, 6e-4 and 1.2e-3 for 200M tokens,
   seed 0 (runs/lr-<arm>-<rate>). Best rate = lowest final validation loss.
   If an arm's best rate is at the edge of the grid, the grid grows one step
   (x2 or /2) in that direction and the check repeats, at most twice per arm.
2. Pretraining, seed 0: 1B tokens at each arm's best rate (runs/<arm>-s0).
   A full run whose final validation loss is not below that of its own 200M-token
   check run has diverged: it is moved aside to runs/old-<arm>-s<seed>-lr<rate>
   and redone at the next lower rate of the grid. Seeds 1 and 2 start from the
   rate seed 0 ended up with.
3. Continual phase, seed 0, on the TemporalWiki set in CL_DATA (held-out articles
   removed from training; see prepare_temporalwiki.py): main condition (lr 3e-4, no replay) for every arm,
   then lr 1e-4 and 1e-3, then replay 0.25 at 3e-4 (runs/cl-<arm>-s0-lr<rate>[-rp<f>]).
4. Pretraining, seeds 1 and 2; then the main continual condition for them.
5. Matched relative rate: arm A at a quarter of its own pretraining peak (6e-4),
   seeds 0-2. Arms B and C peak at 1.2e-3, so their 3e-4 runs are already at a
   quarter; A peaks at 2.4e-3, so its 3e-4 runs are at an eighth.
6. Seeds 1 and 2 for the conditions that had only seed 0: lr 1e-4, then replay
   0.25 at 3e-4, then lr 1e-3.

A finished run directory made with other settings is moved aside to
runs/old-<name>-lr<rate>, never overwritten. Progress goes to runs/queue.log
and the chosen pretraining rates to runs/lr-choice.json.
"""
import json, math, os, re, shutil, subprocess, sys, time

ARMS = "ABC"
GRID = [3e-4, 6e-4, 1.2e-3]
SWEEP_TOKENS = 200_000_000
FULL_TOKENS = 1_000_000_000
MAX_EXTEND = 2
CL_MAIN = 3e-4
CL_LRS = [1e-4, 1e-3]
CL_REPLAY = 0.25
CL_REL = 0.25  # stage 5: continual peak rate as a fraction of the arm's pretraining peak
CL_DATA = "data/temporalwiki-clean"
DRY = "--dry-run" in sys.argv
# GPU memory a run needs free before it starts, by arm: what the training process
# holds in nvidia-smi (B 3740, C 4820 MiB; A estimated from its 4.2 GiB allocator
# peak) plus ~230 MiB. Other programs on the desktop share the card (the KDE lock
# screen alone takes about 1 GB), so the queue waits, with a desktop popup, until
# this much is free, and relaunches a run that runs out of memory anyway.
NEED_MIB = {"A": 4750, "B": 4000, "C": 5050}
OOM_RETRIES = 20
NOTIFY_EVERY_S = 30 * 60
OOM = "out of memory"

os.chdir(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))


def log(msg):
    line = time.strftime("%Y-%m-%d %H:%M ") + msg
    print(line, flush=True)
    if not DRY:
        with open("runs/queue.log", "a") as f:
            f.write(line + "\n")


def config(out):
    try:
        return json.load(open(os.path.join(out, "config.json")))
    except (OSError, ValueError):
        return None


def final_record(out):
    try:
        for line in open(os.path.join(out, "log.jsonl")):
            if '"final"' in line:
                return json.loads(line)
    except OSError:
        pass
    return None


def wait_and_check(out):
    pid = int(open(os.path.join(out, "pid")).read())
    while os.path.exists(f"/proc/{pid}"):
        time.sleep(10)
    rec = final_record(out)
    if rec is not None:
        return rec
    tail = open(os.path.join(out, "stdout.log"), errors="replace").read()[-4000:]
    last = tail.split("Traceback")[-1]
    if "stopped at step" in last:
        log(f"{out} was stopped; queue ends here (rerun to resume)")
        sys.exit(0)
    if "OutOfMemoryError" in last or "CUDA out of memory" in last:
        return OOM
    log(f"{out} crashed; see {out}/stdout.log")
    sys.exit(1)


def gpu_free_mib():
    try:
        out = subprocess.run(["nvidia-smi", "--query-gpu=memory.free", "--format=csv,noheader,nounits"],
                             capture_output=True, text=True, timeout=30).stdout
        return int(out.split()[0])
    except (OSError, subprocess.SubprocessError, ValueError, IndexError):
        return None


def gpu_users():
    """Programs holding GPU memory, largest first, e.g. ['firefox 435 MB', 'Xorg 131 MB']."""
    try:
        table = subprocess.run(["nvidia-smi"], capture_output=True, text=True, timeout=30).stdout
    except (OSError, subprocess.SubprocessError):
        return []
    use = {}
    for m in re.finditer(r"^\|\s+\d+\s+\S+\s+\S+\s+(\d+)\s+(?:C\+G|C|G)\s.*?\s(\d+)MiB\s*\|$", table, re.M):
        try:
            name = open(f"/proc/{m.group(1)}/comm").read().strip()
        except OSError:
            continue
        use[name] = use.get(name, 0) + int(m.group(2))
    return [f"{n} {v} MB" for n, v in sorted(use.items(), key=lambda kv: -kv[1]) if v >= 50]


def notify(title, body, urgent=False):
    """Desktop popup through notify-send; an urgent one stays on screen until dismissed."""
    if not shutil.which("notify-send"):
        return
    try:
        subprocess.run(["notify-send", "-a", "Training queue", "-u", "critical" if urgent else "normal",
                        "-i", "dialog-warning" if urgent else "dialog-information", title, body],
                       timeout=10, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    except (OSError, subprocess.SubprocessError):
        pass


def wait_for_gpu(out, need):
    """Hold the queue until the GPU has `need` MiB free, with a popup every NOTIFY_EVERY_S."""
    free = gpu_free_mib()
    if free is None or free >= need:
        return
    name = os.path.basename(out)
    log(f"waiting for GPU memory before {out}: {free} MiB free, {need} MiB needed")
    told = 0
    while free is not None and free < need:
        if time.time() - told > NOTIFY_EVERY_S:
            users = ", ".join(gpu_users()[:4]) or "unknown"
            notify("Training paused: GPU memory is full",
                   f"The next run ({name}) needs {need / 1024:.1f} GB of GPU memory; "
                   f"{free / 1024:.1f} GB is free.\nUsing the GPU: {users}.\n"
                   "Close something and training starts again by itself.", urgent=True)
            told = time.time()
        time.sleep(60)
        free = gpu_free_mib()
    log(f"GPU memory free again ({free} MiB); starting {out}")
    notify("Training resumed", f"{name} has started.")


def job(out, arm, matches, describe, cmd):
    """Run cmd (a detached launcher that writes <out>/pid) unless <out> is already done."""
    c = config(out)
    if c is not None and not matches(c):
        aside = f"runs/old-{os.path.basename(out)}-lr{c['lr']:g}"
        log(f"moving {out} (made with other settings) aside to {aside}")
        if not DRY:
            os.rename(out, aside)
        c = None
    rec = final_record(out) if c is not None else None
    if rec is not None:
        return rec
    log(f"{'resume' if c is not None else 'start'} {out}: {describe}")
    if DRY:
        return None
    need = NEED_MIB[arm]
    for attempt in range(1, OOM_RETRIES + 1):
        wait_for_gpu(out, need)
        subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL)
        rec = wait_and_check(out)
        if rec != OOM:
            break
        need += 300  # it did not fit: ask for more before the next try
        log(f"{out} ran out of GPU memory (try {attempt}); relaunching once {need} MiB is free")
        time.sleep(60)
    else:
        log(f"{out} ran out of GPU memory {OOM_RETRIES} times; stopping")
        notify("Training stopped", f"{os.path.basename(out)} kept running out of GPU memory.", urgent=True)
        sys.exit(1)
    log(f"done {out}")
    return rec


def pretrain(arm, seed, lr, tokens, out):
    rec = job(out, arm, lambda c: math.isclose(c["lr"], lr) and c["max_tokens"] == tokens,
              f"pretrain arm {arm} seed {seed} lr {lr:g} {tokens // 10**6}M tokens",
              ["env", f"OUT={out}", "src/run_arm.sh", arm, str(seed), "--lr", f"{lr:g}",
               "--max-tokens", str(tokens)])
    if rec is None:  # dry run: placeholder so the whole schedule can be walked
        return 3.0 + abs(math.log(lr / 6e-4))
    v = rec["val_loss"]
    return v if math.isfinite(v) else math.inf


def continual(arm, seed, lr, replay=0.0):
    init = f"runs/{arm}-s{seed}"
    out = f"runs/cl-{arm}-s{seed}-lr{lr:g}" + (f"-rp{replay:g}" if replay else "")
    job(out, arm, lambda c: math.isclose(c["lr"], lr) and math.isclose(c["replay"], replay) and c["init"] == init
        and c["data"] == CL_DATA,
        f"continual from {init}, lr {lr:g}, replay {replay:g}",
        ["src/run_continual.sh", init, out, "--data", CL_DATA, "--lr", f"{lr:g}", "--replay", f"{replay:g}",
         "--seed", str(seed)])


def full_pretrain(arm, seed, choice, lr):
    """1B-token pretraining starting at rate lr; returns the rate that did not diverge."""
    sweep = {float(k): v for k, v in choice[arm]["val_by_lr"].items()}
    out = f"runs/{arm}-s{seed}"
    while True:
        bad = f"runs/old-{arm}-s{seed}-lr{lr:g}"
        rec = final_record(bad) if os.path.isdir(bad) else None
        diverged = rec is not None and not (rec["val_loss"] < sweep[lr])
        if not diverged:
            if rec is not None and not os.path.exists(out) and not DRY:
                log(f"reusing {bad} (moved aside earlier) as {out}")
                os.rename(bad, out)
            v = pretrain(arm, seed, lr, FULL_TOKENS, out)
            if v < sweep[lr] or DRY:
                return lr
            log(f"{out} diverged at lr {lr:g} (val {v:.4f}, check run {sweep[lr]:.4f}); moving it aside to {bad}")
            os.rename(out, bad)
        lower = [r for r in sweep if r < lr]
        if not lower:
            log(f"{out} diverged at the lowest rate; stopping")
            sys.exit(1)
        lr = max(lower)


def best_rate(arm):
    rates = list(GRID)
    for _ in range(MAX_EXTEND + 1):
        vals = {lr: pretrain(arm, 0, lr, SWEEP_TOKENS, f"runs/lr-{arm}-{lr:g}") for lr in rates}
        best = min(rates, key=lambda lr: vals[lr])
        if best == rates[0] and len(rates) < len(GRID) + MAX_EXTEND:
            rates.insert(0, rates[0] / 2)
        elif best == rates[-1] and len(rates) < len(GRID) + MAX_EXTEND:
            rates.append(rates[-1] * 2)
        else:
            return best, vals
    return best, vals


def main():
    os.makedirs("runs", exist_ok=True)
    choice = {}
    for arm in ARMS:
        best, vals = best_rate(arm)
        choice[arm] = {"lr": best, "val_by_lr": {f"{k:g}": v for k, v in sorted(vals.items())}}
        log(f"arm {arm}: best lr {best:g} ({', '.join(f'{k:g}={v:.4f}' for k, v in sorted(vals.items()))})")
    if not DRY:
        with open("runs/lr-choice.json", "w") as f:
            json.dump(choice, f, indent=2)

    for arm in "ACB":  # B-s0 may already exist from the pilot
        choice[arm]["lr_full"] = full_pretrain(arm, 0, choice, choice[arm]["lr"])
    if not DRY:
        with open("runs/lr-choice.json", "w") as f:
            json.dump(choice, f, indent=2)
    for arm in ARMS:
        continual(arm, 0, CL_MAIN)
    for lr in CL_LRS:
        for arm in ARMS:
            continual(arm, 0, lr)
    for arm in ARMS:
        continual(arm, 0, CL_MAIN, CL_REPLAY)
    log("seed 0 complete")

    for seed in (1, 2):
        for arm in ARMS:
            full_pretrain(arm, seed, choice, choice[arm]["lr_full"])
    for seed in (1, 2):
        for arm in ARMS:
            continual(arm, seed, CL_MAIN)
    log("main runs finished")

    for seed in (0, 1, 2):
        for arm in ARMS:
            rel = choice[arm]["lr_full"] * CL_REL
            if not math.isclose(rel, CL_MAIN):
                continual(arm, seed, rel)
    log("relative-rate runs finished")

    # Stage 6 (added after review): seeds 1 and 2 for every seed-0-only condition,
    # most important first, so the rate sweep and replay rest on three seeds.
    for lr, replay in ((CL_LRS[0], 0.0), (CL_MAIN, CL_REPLAY), (CL_LRS[1], 0.0)):
        for seed in (1, 2):
            for arm in ARMS:
                continual(arm, seed, lr, replay)
    log("all runs finished")


if __name__ == "__main__":
    main()
