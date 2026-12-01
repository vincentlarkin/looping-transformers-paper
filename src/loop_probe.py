"""How much does each pass through the block stack contribute? Read-only check of a saved run.

    usage: python -I src/loop_probe.py runs/B-s0 [--max-loops 8] [--windows 16] [--device cpu]

Runs the model's blocks for up to --max-loops passes (a dense run gets one pass)
and, after every block, applies the final LayerNorm and the output head to get
the validation loss at that depth. For a looped model all passes share weights,
so exiting after k passes is the same model with its last passes removed: the
loss after k < trained passes measures what the removed passes were adding, and
k > trained passes tests whether extra passes help or hurt. For a dense model
the exits are the usual logit lens. Also reports the relative size of each
block's update, ||h_out - h_in|| / ||h_in|| averaged over tokens, and the RMS of
the residual stream. Uses the first --windows validation windows, the same ones
train.py evaluates on.
"""
import argparse
import json
import os
import sys

import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from train import GPT, eval_windows  # noqa: E402


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run")
    ap.add_argument("--data", default="data/fineweb-edu/val.bin")
    ap.add_argument("--max-loops", type=int, default=8)
    ap.add_argument("--windows", type=int, default=16)
    ap.add_argument("--bs", type=int, default=4)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--out", default="", help="write the results as JSON here")
    a = ap.parse_args()
    torch.set_num_threads(a.threads)

    cfg = json.load(open(os.path.join(a.run, "config.json")))
    model = GPT(cfg["vocab"], cfg["ctx"], cfg["d"], cfg["heads"], cfg["unique"], cfg["loops"])
    ck = torch.load(os.path.join(a.run, "ckpt.pt"), map_location="cpu", weights_only=False)
    model.load_state_dict(ck["model"])
    model.to(a.device).eval()
    passes = a.max_loops if cfg["loops"] > 1 else 1
    W = eval_windows(a.data, a.windows, cfg["ctx"])

    n_exit = passes * cfg["unique"]
    loss = torch.zeros(n_exit, dtype=torch.float64)
    upd = torch.zeros(n_exit, dtype=torch.float64)
    rms = torch.zeros(n_exit, dtype=torch.float64)
    nb = 0
    for i in range(0, len(W), a.bs):
        w = W[i:i + a.bs].to(a.device)
        x, y = w[:, :-1], w[:, 1:]
        h = model.wte(x) + model.wpe(torch.arange(x.size(1), device=a.device))
        e = 0
        for _ in range(passes):
            for blk in model.blocks:
                h_in = h
                h = blk(h)
                upd[e] += ((h - h_in).norm(dim=-1) / h_in.norm(dim=-1)).mean().item()
                rms[e] += h.pow(2).mean().sqrt().item()
                logits = model.head(model.ln_f(h))
                loss[e] += F.cross_entropy(logits.view(-1, logits.size(-1)), y.reshape(-1)).item()
                del logits
                e += 1
        nb += 1
    loss, upd, rms = loss / nb, upd / nb, rms / nb

    print(f"{a.run}: unique={cfg['unique']} loops={cfg['loops']} (trained), "
          f"{a.windows} windows x {cfg['ctx']} tokens of {a.data}")
    print(" pass block  depth   loss    rel_update  resid_rms")
    rows = []
    for e in range(n_exit):
        p, b = divmod(e, cfg["unique"])
        mark = "  <- trained depth" if e + 1 == cfg["unique"] * cfg["loops"] else ""
        print(f"  {p + 1:3d}  {b + 1:3d}   {e + 1:4d}   {loss[e]:.4f}   {upd[e]:.4f}     {rms[e]:.3f}{mark}")
        rows.append({"pass": p + 1, "block": b + 1, "depth": e + 1, "loss": loss[e].item(),
                     "rel_update": upd[e].item(), "resid_rms": rms[e].item()})
    if a.out:
        with open(a.out, "w") as f:
            json.dump({"run": a.run, "config": cfg, "windows": a.windows, "rows": rows}, f, indent=1)


if __name__ == "__main__":
    main()
