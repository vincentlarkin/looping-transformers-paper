"""Trainer for the study: dense vs looped GPT-2-style language models.

One file so it runs under `python -I`. The three arms of the study:
  A  dense, iso-param   --unique 3  --loops 1
  B  looped             --unique 3  --loops 4
  C  dense, iso-depth   --unique 12 --loops 1   (GPT-2 small)

Turing GPUs (RTX 20xx) have no bf16, so training uses fp16 autocast with a
GradScaler. Skipped (overflowed) steps are counted and logged because they are
the first sign of fp16 instability.
"""
import argparse
import json
import math
import os
import signal
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


# ---------------------------------------------------------------- model

class Attention(nn.Module):
    def __init__(self, d, n_head):
        super().__init__()
        self.n_head = n_head
        self.qkv = nn.Linear(d, 3 * d, bias=False)
        self.proj = nn.Linear(d, d, bias=False)
        self.proj.is_residual_out = True

    def forward(self, x):
        B, T, C = x.shape
        q, k, v = self.qkv(x).split(C, dim=2)
        q, k, v = (t.view(B, T, self.n_head, C // self.n_head).transpose(1, 2) for t in (q, k, v))
        y = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        return self.proj(y.transpose(1, 2).contiguous().view(B, T, C))


class MLP(nn.Module):
    def __init__(self, d):
        super().__init__()
        self.fc = nn.Linear(d, 4 * d, bias=False)
        self.proj = nn.Linear(4 * d, d, bias=False)
        self.proj.is_residual_out = True

    def forward(self, x):
        return self.proj(F.gelu(self.fc(x), approximate="tanh"))


class Block(nn.Module):
    def __init__(self, d, n_head):
        super().__init__()
        self.ln1 = nn.LayerNorm(d)
        self.attn = Attention(d, n_head)
        self.ln2 = nn.LayerNorm(d)
        self.mlp = MLP(d)

    def forward(self, x):
        x = x + self.attn(self.ln1(x))
        return x + self.mlp(self.ln2(x))


class GPT(nn.Module):
    """Pre-LN GPT. The `unique` blocks run in order, and the whole stack repeats
    `loops` times. Effective depth is unique * loops; residual-output weights are
    initialised for the effective depth, so arm B starts like arm C."""

    def __init__(self, vocab, ctx, d, n_head, unique, loops):
        super().__init__()
        self.loops = loops
        self.wte = nn.Embedding(vocab, d)
        self.wpe = nn.Embedding(ctx, d)
        self.blocks = nn.ModuleList(Block(d, n_head) for _ in range(unique))
        self.ln_f = nn.LayerNorm(d)
        self.head = nn.Linear(d, vocab, bias=False)
        self.head.weight = self.wte.weight  # tied
        eff_depth = unique * loops
        for m in self.modules():
            if isinstance(m, nn.Linear):
                std = 0.02 / math.sqrt(2 * eff_depth) if getattr(m, "is_residual_out", False) else 0.02
                nn.init.normal_(m.weight, 0.0, std)
            elif isinstance(m, nn.Embedding):
                nn.init.normal_(m.weight, 0.0, 0.02)

    def forward(self, idx, targets=None, stats=False):
        T = idx.size(1)
        x = self.wte(idx) + self.wpe(torch.arange(T, device=idx.device))
        rms = []
        for _ in range(self.loops):
            for blk in self.blocks:
                x = blk(x)
                if stats:
                    rms.append(x.float().pow(2).mean().sqrt().item())
        logits = self.head(self.ln_f(x))
        loss = None
        if targets is not None:
            loss = F.cross_entropy(logits.float().view(-1, logits.size(-1)), targets.reshape(-1))
        return logits, loss, rms


# ---------------------------------------------------------------- data

class TrainData:
    """Random windows from a uint16 token file; the RNG state is checkpointed."""

    def __init__(self, path, B, T, seed):
        self.d = np.memmap(path, dtype=np.uint16, mode="r")
        self.B, self.T = B, T
        self.rng = np.random.default_rng(seed)

    def batch(self):
        ix = self.rng.integers(0, len(self.d) - self.T - 1, self.B)
        buf = np.stack([self.d[i:i + self.T + 1] for i in ix]).astype(np.int64)
        t = torch.from_numpy(buf).pin_memory().cuda(non_blocking=True)
        return t[:, :-1], t[:, 1:]


def eval_windows(path, n, T):
    """The first n non-overlapping windows of the val file: identical for every arm."""
    d = np.memmap(path, dtype=np.uint16, mode="r")
    assert len(d) > n * T + 1, "val file too small"
    buf = np.stack([d[i * T:i * T + T + 1] for i in range(n)]).astype(np.int64)
    return torch.from_numpy(buf)


# ---------------------------------------------------------------- training

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True, help="dir with train.bin and val.bin")
    ap.add_argument("--out", required=True)
    ap.add_argument("--unique", type=int, default=3)
    ap.add_argument("--loops", type=int, default=4)
    ap.add_argument("--d", type=int, default=768)
    ap.add_argument("--heads", type=int, default=12)
    ap.add_argument("--ctx", type=int, default=1024)
    ap.add_argument("--vocab", type=int, default=50304)  # GPT-2 50257 padded to /64
    ap.add_argument("--micro", type=int, default=8)
    ap.add_argument("--batch-tokens", type=int, default=2 ** 19)
    ap.add_argument("--max-tokens", type=int, default=1_000_000_000)
    ap.add_argument("--max-steps", type=int, default=0, help="override; 0 = from max-tokens")
    ap.add_argument("--lr", type=float, default=6e-4)
    ap.add_argument("--min-lr-frac", type=float, default=0.1)
    ap.add_argument("--warmup", type=int, default=200)
    ap.add_argument("--wd", type=float, default=0.1)
    ap.add_argument("--clip", type=float, default=1.0)
    ap.add_argument("--eval-every", type=int, default=100)
    ap.add_argument("--eval-windows", type=int, default=160)
    ap.add_argument("--ckpt-every", type=int, default=250)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--compile", action="store_true")
    a = ap.parse_args()

    os.makedirs(a.out, exist_ok=True)
    torch.manual_seed(a.seed)
    dev = "cuda"
    accum = a.batch_tokens // (a.micro * a.ctx)
    assert accum * a.micro * a.ctx == a.batch_tokens, "batch-tokens must divide by micro*ctx"
    max_steps = a.max_steps or a.max_tokens // a.batch_tokens

    raw = GPT(a.vocab, a.ctx, a.d, a.heads, a.unique, a.loops).to(dev)
    n_params = sum(p.numel() for p in raw.parameters())
    n_embed = raw.wte.weight.numel() + raw.wpe.weight.numel()
    model = torch.compile(raw) if a.compile else raw

    decay = [p for p in raw.parameters() if p.dim() >= 2]
    no_decay = [p for p in raw.parameters() if p.dim() < 2]
    opt = torch.optim.AdamW([{"params": decay, "weight_decay": a.wd},
                             {"params": no_decay, "weight_decay": 0.0}],
                            lr=a.lr, betas=(0.9, 0.95), eps=1e-8, fused=True)
    scaler = torch.amp.GradScaler("cuda")
    train = TrainData(os.path.join(a.data, "train.bin"), a.micro, a.ctx, a.seed)
    val = eval_windows(os.path.join(a.data, "val.bin"), a.eval_windows, a.ctx)

    step, skipped = 0, 0
    ckpt_path = os.path.join(a.out, "ckpt.pt")
    if os.path.exists(ckpt_path):
        ck = torch.load(ckpt_path, map_location=dev, weights_only=False)
        raw.load_state_dict(ck["model"])
        opt.load_state_dict(ck["opt"])
        scaler.load_state_dict(ck["scaler"])
        train.rng.bit_generator.state = ck["data_rng"]
        step, skipped = ck["step"], ck["skipped"]
        print(f"resumed at step {step}", flush=True)
    else:
        with open(os.path.join(a.out, "config.json"), "w") as f:
            json.dump({**vars(a), "params": n_params, "non_embedding_params": n_params - n_embed,
                       "accum": accum, "max_steps": max_steps,
                       "torch": torch.__version__, "gpu": torch.cuda.get_device_name(0)}, f, indent=2)
    print(f"arm unique={a.unique} loops={a.loops}: {n_params / 1e6:.1f}M params "
          f"({(n_params - n_embed) / 1e6:.1f}M non-embedding), micro {a.micro} x accum {accum}, "
          f"{max_steps} steps", flush=True)

    stop = {"flag": False}
    signal.signal(signal.SIGTERM, lambda *_: stop.update(flag=True))
    signal.signal(signal.SIGINT, lambda *_: stop.update(flag=True))

    def save():
        tmp = ckpt_path + ".tmp"
        torch.save({"model": raw.state_dict(), "opt": opt.state_dict(), "scaler": scaler.state_dict(),
                    "data_rng": train.rng.bit_generator.state, "step": step, "skipped": skipped,
                    "args": vars(a)}, tmp)
        os.replace(tmp, ckpt_path)

    def lr_at(s):
        if s < a.warmup:
            return a.lr * (s + 1) / a.warmup
        p = min(1.0, (s - a.warmup) / max(1, max_steps - a.warmup))
        return a.lr * (a.min_lr_frac + (1 - a.min_lr_frac) * 0.5 * (1 + math.cos(math.pi * p)))

    @torch.no_grad()
    def evaluate():
        raw.eval()
        losses = []
        for i in range(0, len(val), a.micro):
            b = val[i:i + a.micro].to(dev)
            with torch.autocast("cuda", dtype=torch.float16):
                _, loss, _ = model(b[:, :-1], b[:, 1:])
            losses.append(loss.item())
        with torch.autocast("cuda", dtype=torch.float16):
            _, _, rms = raw(val[:1, :-1].to(dev), stats=True)
        raw.train()
        return sum(losses) / len(losses), rms

    log = open(os.path.join(a.out, "log.jsonl"), "a")
    t_last = time.time()
    while step < max_steps:
        lr = lr_at(step)
        for g in opt.param_groups:
            g["lr"] = lr
        if step % a.eval_every == 0:
            vl, rms = evaluate()
            rec = {"step": step, "tokens": step * a.batch_tokens, "val_loss": vl, "resid_rms": rms}
            log.write(json.dumps(rec) + "\n"); log.flush()
            print(f"step {step} val {vl:.4f} resid_rms last {rms[-1]:.1f}", flush=True)
            t_last = time.time()

        opt.zero_grad(set_to_none=True)
        tl = torch.zeros((), device=dev)
        for _ in range(accum):
            x, y = train.batch()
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
        rec = {"step": step, "loss": tl.item(), "lr": lr, "grad_norm": gn.item(), "scale": scale_before,
               "skipped": skipped, "tok_per_s": a.batch_tokens / dt,
               "mem_gb": torch.cuda.max_memory_allocated() / 2 ** 30}
        log.write(json.dumps(rec) + "\n"); log.flush()
        if step % 10 == 0 or step < 5:
            print(f"step {step}/{max_steps} loss {rec['loss']:.4f} gn {rec['grad_norm']:.3f} "
                  f"scale {scale_before:.0f} skipped {skipped} {rec['tok_per_s'] / 1e3:.1f}k tok/s "
                  f"mem {rec['mem_gb']:.2f} GB", flush=True)
        if step % a.ckpt_every == 0 or stop["flag"]:
            save()
        if stop["flag"]:
            print(f"stopped at step {step}, checkpoint saved", flush=True)
            return

    vl, rms = evaluate()
    log.write(json.dumps({"step": step, "tokens": step * a.batch_tokens, "val_loss": vl,
                          "resid_rms": rms, "final": True}) + "\n")
    save()
    print(f"done: step {step} val {vl:.4f} skipped {skipped}", flush=True)


if __name__ == "__main__":
    main()
