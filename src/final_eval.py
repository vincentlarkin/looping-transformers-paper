"""Per-window losses of a continual run at its start and its end, on larger
held-out sets than the in-run evals (which use the first 160 windows).

    usage: python -I src/final_eval.py <runs/cl-...> [...] [--fineweb 2000] [--device cuda]

The start is the pretraining checkpoint the run began from; its result is
cached in <pretraining run>/final_eval.json, since several continual runs share
it. The end goes to <cl run>/final_eval.json. Each file holds, per eval set,
the loss of every window (nats/token) and their mean. The FineWeb-Edu set is
the first N windows of its val.bin (the in-run set is the first 160 of these);
each Wikipedia month uses every window of its held-out val.bin.
"""
import argparse
import json
import os
import sys

import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from train import GPT, eval_windows  # noqa: E402

MONTHS = ["0809", "0910", "1011", "1112"]


def load(run, dev):
    c = json.load(open(os.path.join(run, "config.json")))
    pre = c.get("pretrain", c)
    m = GPT(pre["vocab"], pre["ctx"], pre["d"], pre["heads"], pre["unique"], pre["loops"])
    ck = torch.load(os.path.join(run, "ckpt.pt"), map_location="cpu", weights_only=False)
    m.load_state_dict(ck["model"])
    return m.to(dev).eval(), pre["ctx"]


@torch.no_grad()
def window_losses(model, windows, dev, bs):
    out = []
    for i in range(0, len(windows), bs):
        b = windows[i:i + bs].to(dev)
        with torch.autocast(dev, dtype=torch.float16, enabled=(dev == "cuda")):
            logits, _, _ = model(b[:, :-1])
        nll = F.cross_entropy(logits.float().transpose(1, 2), b[:, 1:], reduction="none")
        out += nll.mean(1).tolist()
    return out


def evaluate(run, sets, dev, bs):
    model, ctx = load(run, dev)
    res = {}
    for name, (path, n) in sets.items():
        w = eval_windows(path, n, ctx) if n else eval_windows(path, os.path.getsize(path) // 2 // ctx - 1, ctx)
        losses = window_losses(model, w, dev, bs)
        res[name] = {"mean": sum(losses) / len(losses), "n": len(losses), "losses": losses}
        print(f"  {run} {name}: {res[name]['mean']:.4f} over {len(losses)} windows", flush=True)
    del model
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("runs", nargs="+")
    ap.add_argument("--fineweb", type=int, default=2000)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--bs", type=int, default=4)
    ap.add_argument("--out-name", default="final_eval.json")
    a = ap.parse_args()
    for run in a.runs:
        c = json.load(open(os.path.join(run, "config.json")))
        sets = {"fineweb": (os.path.join(c["replay_data"], "val.bin"), a.fineweb)}
        for m in MONTHS:
            sets[m] = (os.path.join(c["data"], m, "val.bin"), 0)
        for which, path in (("start", c["init"]), ("end", run)):
            dest = os.path.join(path, a.out_name)
            if os.path.exists(dest):
                old = json.load(open(dest))
                if old.get("sets") == {k: [p, n] for k, (p, n) in sets.items()}:
                    print(f"{which}: {dest} already done")
                    continue
            res = evaluate(path, sets, a.device, a.bs)
            with open(dest + ".tmp", "w") as f:
                json.dump({"sets": {k: [p, n] for k, (p, n) in sets.items()}, "results": res}, f)
            os.replace(dest + ".tmp", dest)


if __name__ == "__main__":
    main()
