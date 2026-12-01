"""Tokenize FineWeb-Edu parquet shards into GPT-2 uint16 token files.

Usage: python -I prepare_fineweb.py <raw_dir> <out_dir> [--val-tokens N]

Writes <out_dir>/val.bin (the first N tokens' worth of documents from the first
shard) and <out_dir>/train.bin (everything else). Each document is preceded by
the GPT-2 end-of-text token, as in nanoGPT.
"""
import argparse
import glob
import os

import numpy as np
import pyarrow.parquet as pq
import tiktoken


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("raw_dir")
    ap.add_argument("out_dir")
    ap.add_argument("--val-tokens", type=int, default=10_000_000)
    ap.add_argument("--threads", type=int, default=os.cpu_count())
    a = ap.parse_args()

    enc = tiktoken.get_encoding("gpt2")
    eot = enc.eot_token
    os.makedirs(a.out_dir, exist_ok=True)
    files = sorted(glob.glob(os.path.join(a.raw_dir, "*.parquet")))
    assert files, "no parquet files found"

    val_f = open(os.path.join(a.out_dir, "val.bin.tmp"), "wb")
    train_f = open(os.path.join(a.out_dir, "train.bin.tmp"), "wb")
    n_val = n_train = n_docs = 0
    for path in files:
        pf = pq.ParquetFile(path)
        for rg in range(pf.num_row_groups):
            texts = pf.read_row_group(rg, columns=["text"]).column("text").to_pylist()
            toks = enc.encode_ordinary_batch(texts, num_threads=a.threads)
            for t in toks:
                arr = np.empty(len(t) + 1, dtype=np.uint16)
                arr[0] = eot
                arr[1:] = t
                if n_val < a.val_tokens:
                    val_f.write(arr.tobytes())
                    n_val += len(arr)
                else:
                    train_f.write(arr.tobytes())
                    n_train += len(arr)
            n_docs += len(texts)
            print(f"{os.path.basename(path)} rg {rg + 1}/{pf.num_row_groups}: "
                  f"docs {n_docs:,} val {n_val:,} train {n_train:,}", flush=True)
    val_f.close()
    train_f.close()
    os.replace(os.path.join(a.out_dir, "val.bin.tmp"), os.path.join(a.out_dir, "val.bin"))
    os.replace(os.path.join(a.out_dir, "train.bin.tmp"), os.path.join(a.out_dir, "train.bin"))
    print(f"done: {n_docs:,} docs, val {n_val:,} tokens, train {n_train:,} tokens")


if __name__ == "__main__":
    main()
