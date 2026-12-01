"""Continual phase: train a pretrained model on TemporalWiki diff sets, month by month.

    usage: python -I src/continual.py --init runs/B-s0 --out runs/cl-B-s0-lr0.0003 \
               [--lr 3e-4] [--replay 0.0] [--compile]

Loads the weights in <init>/ckpt.pt and the model shape from <init>/config.json,
then trains on the months in order (0809, 0910, 1011, 1112). Each month gets
--tokens-per-month tokens of random windows from that month's diff set, with
its own linear warmup and cosine decay (re-warm, re-decay). AdamW moments and the
fp16 loss scale carry over from pretraining (--fresh-opt resets them instead; a fresh
AdamW makes the first updates large enough to wreck the model, which would show up
as "forgetting" that has nothing to do with the architecture).
With --replay f, a fraction f of each batch's micro-batches comes from the
FineWeb-Edu pretraining data instead (same compute, fewer new tokens).

Evaluates before the first month and then every --evals-per-month times per month:
- loss on FineWeb-Edu val (the pretraining distribution): forgetting of pretraining
- loss on the val split of every month, seen or not: forgetting and learning
- TemporalWiki probes: mean NLL of the object given "subject relation", for the
  changed and unchanged facts of every month
- per-layer residual-stream RMS
Each eval is one {"eval": true, ...} line in <out>/log.jsonl; the last has "final".

Checkpoints every --ckpt-every steps and on SIGTERM; rerun the same command to resume.
"""
import argparse
import csv
import json
import math
import os
import signal
import sys
import time

import numpy as np
import tiktoken
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))  # -I drops the script dir
from train import GPT, TrainData, eval_windows  # noqa: E402

MONTHS = ["0809", "0910", "1011", "1112"]


def load_probes(path, enc, ctx):
    """Token sequences [eot] + "subject relation" + " object", and the object's start index."""
    seqs = []
    with open(path, newline="") as f:
        for row in csv.DictReader(f):
            pre = [enc.eot_token] + enc.encode_ordinary(f"{row['subject']} {row['relation']}")
            obj = enc.encode_ordinary(f" {row['object']}")
            if obj and len(pre) + len(obj) <= ctx:
                seqs.append((pre + obj, len(pre)))
    return seqs


@torch.no_grad()
def probe_nll(model, seqs, dev, bs=64):
    """Mean over probes of the mean NLL of the object tokens."""
    total, n = 0.0, 0
    for i in range(0, len(seqs), bs):
        chunk = seqs[i:i + bs]
        L = max(len(s) for s, _ in chunk)
        x = torch.zeros(len(chunk), L, dtype=torch.long)
        mask = torch.zeros(len(chunk), L - 1)
        for j, (s, start) in enumerate(chunk):
            x[j, :len(s)] = torch.tensor(s)
            mask[j, start - 1:len(s) - 1] = 1  # positions whose next token is an object token
        x, mask = x.to(dev), mask.to(dev)
        with torch.autocast("cuda", dtype=torch.float16):
            logits, _, _ = model(x[:, :-1])
        nll = torch.nn.functional.cross_entropy(logits.float().transpose(1, 2), x[:, 1:], reduction="none")
        total += ((nll * mask).sum(1) / mask.sum(1)).sum().item()
        n += len(chunk)
    return total / n


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--init", required=True, help="pretraining run dir with ckpt.pt and config.json")
    ap.add_argument("--out", required=True)
    ap.add_argument("--data", default="data/temporalwiki")
    ap.add_argument("--replay-data", default="data/fineweb-edu")
    ap.add_argument("--tokens-per-month", type=int, default=50_000_000)
    ap.add_argument("--batch-tokens", type=int, default=2 ** 17)
    ap.add_argument("--micro", type=int, default=0, help="0 = same as pretraining")
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--min-lr-frac", type=float, default=0.1)
    ap.add_argument("--warmup", type=int, default=20, help="steps, at the start of every month")
    ap.add_argument("--wd", type=float, default=0.1)
    ap.add_argument("--clip", type=float, default=1.0)
    ap.add_argument("--replay", type=float, default=0.0)
    ap.add_argument("--evals-per-month", type=int, default=4)
    ap.add_argument("--eval-windows", type=int, default=160)
    ap.add_argument("--probe-batch", type=int, default=64)
    ap.add_argument("--ckpt-every", type=int, default=100)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--max-months", type=int, default=len(MONTHS))
    ap.add_argument("--fresh-opt", action="store_true")
    ap.add_argument("--compile", action="store_true")
    a = ap.parse_args()

    pre = json.load(open(os.path.join(a.init, "config.json")))
    micro = a.micro or pre["micro"]
    ctx = pre["ctx"]
    months = MONTHS[:a.max_months]
    accum = a.batch_tokens // (micro * ctx)
    assert accum * micro * ctx == a.batch_tokens, "batch-tokens must divide by micro*ctx"
    n_replay = round(a.replay * accum)
    spm = a.tokens_per_month // a.batch_tokens  # steps per month
    total = spm * len(months)
    eval_points = {round(j * spm / a.evals_per_month) for j in range(a.evals_per_month)}  # within a month
    os.makedirs(a.out, exist_ok=True)
    dev = "cuda"
    torch.manual_seed(a.seed)

    raw = GPT(pre["vocab"], ctx, pre["d"], pre["heads"], pre["unique"], pre["loops"]).to(dev)
    model = torch.compile(raw) if a.compile else raw
    decay = [p for p in raw.parameters() if p.dim() >= 2]
    no_decay = [p for p in raw.parameters() if p.dim() < 2]
    opt = torch.optim.AdamW([{"params": decay, "weight_decay": a.wd},
                             {"params": no_decay, "weight_decay": 0.0}],
                            lr=a.lr, betas=(0.9, 0.95), eps=1e-8, fused=True)
    scaler = torch.amp.GradScaler("cuda")

    enc = tiktoken.get_encoding("gpt2")
    vals = {"fineweb": eval_windows(os.path.join(a.replay_data, "val.bin"), a.eval_windows, ctx)}
    for m in MONTHS:  # every month, including ones not trained on here
        vals[m] = eval_windows(os.path.join(a.data, m, "val.bin"), a.eval_windows, ctx)
    probes = {f"{m}_{k}": load_probes(os.path.join(a.data, "probes", f"{m}_{k}.csv"), enc, ctx)
              for m in MONTHS for k in ("changed", "unchanged")}
    replay = TrainData(os.path.join(a.replay_data, "train.bin"), micro, ctx, a.seed + 1000)

    def month_data(i):
        return TrainData(os.path.join(a.data, months[i], "train.bin"), micro, ctx, a.seed + i)

    def month_of(s):
        return min(s // spm, len(months) - 1)

    step, skipped, last_eval = 0, 0, -1
    ckpt_path = os.path.join(a.out, "ckpt.pt")
    if os.path.exists(ckpt_path):
        ck = torch.load(ckpt_path, map_location=dev, weights_only=False)
        raw.load_state_dict(ck["model"])
        opt.load_state_dict(ck["opt"])
        scaler.load_state_dict(ck["scaler"])
        step, skipped, last_eval = ck["step"], ck["skipped"], ck["last_eval"]
        cur = month_of(step)
        data = month_data(cur)
        if step % spm:  # mid-month; at a month boundary the next month starts fresh
            data.rng.bit_generator.state = ck["data_rng"]
        replay.rng.bit_generator.state = ck["replay_rng"]
        print(f"resumed at step {step}", flush=True)
    else:
        init = torch.load(os.path.join(a.init, "ckpt.pt"), map_location=dev, weights_only=False)
        raw.load_state_dict(init["model"])
        if not a.fresh_opt:
            opt.load_state_dict(init["opt"])
            scaler.load_state_dict(init["scaler"])
        assert init["step"] == pre["max_steps"], f"{a.init} has not finished pretraining"
        del init
        cur = 0
        data = month_data(0)
        with open(os.path.join(a.out, "config.json"), "w") as f:
            json.dump({**vars(a), "pretrain": {k: pre[k] for k in ("unique", "loops", "d", "heads", "ctx",
                                                                    "vocab", "lr", "seed", "max_tokens")},
                       "micro": micro, "accum": accum, "replay_micro_batches": n_replay,
                       "steps_per_month": spm, "total_steps": total, "months": months,
                       "probe_counts": {k: len(v) for k, v in probes.items()},
                       "torch": torch.__version__, "gpu": torch.cuda.get_device_name(0)}, f, indent=2)
    print(f"init {a.init} unique={pre['unique']} loops={pre['loops']}: {len(months)} months x {spm} steps, "
          f"micro {micro} x accum {accum} ({n_replay} replay), lr {a.lr:g}", flush=True)

    stop = {"flag": False}
    signal.signal(signal.SIGTERM, lambda *_: stop.update(flag=True))
    signal.signal(signal.SIGINT, lambda *_: stop.update(flag=True))

    def save():
        tmp = ckpt_path + ".tmp"
        torch.save({"model": raw.state_dict(), "opt": opt.state_dict(), "scaler": scaler.state_dict(),
                    "data_rng": data.rng.bit_generator.state, "replay_rng": replay.rng.bit_generator.state,
                    "step": step, "skipped": skipped, "last_eval": last_eval, "args": vars(a)}, tmp)
        os.replace(tmp, ckpt_path)

    def lr_at(s):
        s %= spm
        if s < a.warmup:
            return a.lr * (s + 1) / a.warmup
        p = (s - a.warmup) / max(1, spm - a.warmup)
        return a.lr * (a.min_lr_frac + (1 - a.min_lr_frac) * 0.5 * (1 + math.cos(math.pi * p)))

    @torch.no_grad()
    def evaluate():
        raw.eval()
        rec = {"eval": True, "step": step, "months_done": step / spm}
        for name, v in vals.items():
            losses = []
            for i in range(0, len(v), micro):
                b = v[i:i + micro].to(dev)
                with torch.autocast("cuda", dtype=torch.float16):
                    _, loss, _ = model(b[:, :-1], b[:, 1:])
                losses.append(loss.item())
            rec[f"val_{name}"] = sum(losses) / len(losses)
        for name, seqs in probes.items():
            rec[f"probe_{name}"] = probe_nll(raw, seqs, dev, a.probe_batch)
        with torch.autocast("cuda", dtype=torch.float16):
            _, _, rec["resid_rms"] = raw(vals["fineweb"][:1, :-1].to(dev), stats=True)
        raw.train()
        return rec

    log = open(os.path.join(a.out, "log.jsonl"), "a")
    t_last = time.time()
    while True:
        if step % spm in eval_points and step > last_eval:
            rec = evaluate()
            last_eval = step
            if step >= total:
                rec["final"] = True
            log.write(json.dumps(rec) + "\n"); log.flush()
            print(f"step {step} eval fineweb {rec['val_fineweb']:.4f} "
                  + " ".join(f"{m} {rec['val_' + m]:.4f}" for m in MONTHS)
                  + f" | unchanged {np.mean([rec[f'probe_{m}_unchanged'] for m in MONTHS]):.3f}", flush=True)
            t_last = time.time()
        if step >= total:
            break
        if month_of(step) != cur:
            cur = month_of(step)
            data = month_data(cur)

        lr = lr_at(step)
        for g in opt.param_groups:
            g["lr"] = lr
        opt.zero_grad(set_to_none=True)
        tl = torch.zeros((), device=dev)
        for k in range(accum):
            x, y = (replay if k < n_replay else data).batch()
            with torch.autocast("cuda", dtype=torch.float16):
                _, loss, _ = model(x, y)
            loss = loss / accum
            tl += loss.detach()
            scaler.scale(loss).backward()
        scaler.unscale_(opt)
        gn = torch.nn.utils.clip_grad_norm_(raw.parameters(), a.clip)
        scale_before = scaler.get_scale()
        scaler.step(opt)
        scaler.update()
        if not math.isfinite(gn.item()):
            skipped += 1
        step += 1

        torch.cuda.synchronize()
        dt = time.time() - t_last
        t_last = time.time()
        rec = {"step": step, "month": months[(step - 1) // spm], "loss": tl.item(), "lr": lr,
               "grad_norm": gn.item(), "scale": scale_before, "skipped": skipped,
               "tok_per_s": a.batch_tokens / dt, "mem_gb": torch.cuda.max_memory_allocated() / 2 ** 30}
        log.write(json.dumps(rec) + "\n"); log.flush()
        if step % 20 == 0 or step < 3:
            print(f"step {step}/{total} {rec['month']} loss {rec['loss']:.4f} gn {rec['grad_norm']:.3f} "
                  f"skipped {skipped} {rec['tok_per_s'] / 1e3:.1f}k tok/s", flush=True)
        if step % a.ckpt_every == 0 or stop["flag"]:
            save()
        if stop["flag"]:
            print(f"stopped at step {step}, checkpoint saved", flush=True)
            return
    save()
    print(f"done: step {step}", flush=True)


if __name__ == "__main__":
    main()
