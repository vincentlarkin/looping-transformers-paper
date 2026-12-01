"""How much of a validation set also appears in training data?

    usage: python -I src/check_overlap.py --val V1.bin [V2.bin ...] --train T1.bin [T2.bin ...]
                                          [--n 13] [--val-tokens N]

Files are uint16 GPT-2 token files with end-of-text (50256) before each chunk.
Reports, over the val files together:
  exact   share of val chunks (end-of-text to end-of-text) found verbatim in any train file
  ngram   share of distinct val n-grams (default 13 tokens, none spanning an
          end-of-text) found anywhere in the train files; this also catches
          near-duplicates such as an edited revision of the same paragraph
--val-tokens keeps only the first N tokens of each val file.
"""
import argparse
import hashlib

import numpy as np

EOT = 50256
MUL = np.uint64(0x9E3779B97F4A7C15)
BLOCK = 20_000_000


def chunk_hashes(a):
    starts = np.flatnonzero(a == EOT)
    ends = np.append(starts[1:], len(a))
    return {hashlib.blake2b(a[s:e].tobytes(), digest_size=12).digest() for s, e in zip(starts, ends)}


def ngram_hashes(a, n, positions=False):
    """Rolling hash of every n-token window that contains no end-of-text (uint64, wraps).
    With positions=True also returns each kept window's start index in a."""
    a64 = a.astype(np.uint64) + np.uint64(1)
    L = len(a) - n + 1
    if L <= 0:
        e = np.zeros(0, dtype=np.uint64)
        return (e, np.zeros(0, dtype=np.int64)) if positions else e
    h = np.zeros(L, dtype=np.uint64)
    for j in range(n):
        h *= MUL
        h += a64[j:j + L]
    c = np.concatenate([[0], np.cumsum(a == EOT)])
    keep = (c[n:n + L] - c[:L]) == 0
    return (h[keep], np.flatnonzero(keep)) if positions else h[keep]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--val", nargs="+", required=True)
    ap.add_argument("--train", nargs="+", required=True)
    ap.add_argument("--n", type=int, default=13)
    ap.add_argument("--val-tokens", type=int, default=0)
    a = ap.parse_args()

    vals = [np.fromfile(p, dtype=np.uint16) for p in a.val]
    if a.val_tokens:
        vals = [v[:a.val_tokens] for v in vals]
    vchunks = set().union(*(chunk_hashes(v) for v in vals))
    V = np.unique(np.concatenate([ngram_hashes(v, a.n) for v in vals]))
    found = np.zeros(len(V), dtype=bool)
    exact = set()
    for p in a.train:
        t = np.memmap(p, dtype=np.uint16, mode="r")
        exact |= vchunks & chunk_hashes(t)
        for s in range(0, len(t), BLOCK):
            h = ngram_hashes(np.asarray(t[s:s + BLOCK + a.n - 1]), a.n)
            i = np.searchsorted(V, h)
            ok = i < len(V)
            i, h = i[ok], h[ok]
            found[i[V[i] == h]] = True
    print(f"val: {len(vchunks)} distinct chunks, {len(V)} distinct {a.n}-grams; "
          f"train: {sum(len(np.memmap(p, dtype=np.uint16, mode='r')) for p in a.train) / 1e6:.0f}M tokens")
    print(f"exact  {100 * len(exact) / len(vchunks):6.2f}% of val chunks appear verbatim in train")
    print(f"ngram  {100 * found.mean():6.2f}% of val {a.n}-grams appear in train")


if __name__ == "__main__":
    main()
