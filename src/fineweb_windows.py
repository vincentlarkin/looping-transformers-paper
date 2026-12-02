"""Loss on each of the 160 FineWeb-Edu windows the in-run evals use, at the
start and the end of continual runs, so analyze.py can tell whether a rise is
spread over the windows or concentrated in a few.

    usage: python -I src/fineweb_windows.py <runs/cl-...> [...] [--device cuda]

The start is the pretraining checkpoint a run began from; its result goes to
<pretraining run>/fineweb160.json, shared by every continual run from it. The
end goes to <cl run>/fineweb160.json. Each file holds the loss of every window
(nats/token) and their mean, which matches the logged val_fineweb up to fp16
rounding.
"""
import argparse
import json
import os
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from final_eval import load, window_losses  # noqa: E402
from train import eval_windows  # noqa: E402

N_WINDOWS = 160  # the in-run eval set: the first 160 windows of val.bin
OUT = "fineweb160.json"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("runs", nargs="+")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--bs", type=int, default=4)
    a = ap.parse_args()
    for run in a.runs:
        c = json.load(open(os.path.join(run, "config.json")))
        val = os.path.join(c["replay_data"], "val.bin")
        for path in (c["init"], run):
            dest = os.path.join(path, OUT)
            if os.path.exists(dest):
                continue
            model, ctx = load(path, a.device)
            losses = window_losses(model, eval_windows(val, N_WINDOWS, ctx), a.device, a.bs)
            del model
            res = {"data": val, "n": len(losses), "mean": sum(losses) / len(losses), "losses": losses}
            with open(dest + ".tmp", "w") as f:
                json.dump(res, f)
            os.replace(dest + ".tmp", dest)
            print(f"{path}: {res['mean']:.4f} over {res['n']} windows", flush=True)


if __name__ == "__main__":
    main()
