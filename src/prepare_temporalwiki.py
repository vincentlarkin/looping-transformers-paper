"""Tokenize the TemporalWiki diff sets for the continual phase, holding out whole articles.

Usage: python -I prepare_temporalwiki.py <raw_dir> <out_dir> [--holdout-per-mille 8]

<raw_dir> holds the unzipped TWiki_Diffsets/ and twiki_probes/ from
huggingface.co/datasets/seonghyeonye/TemporalWiki. Each row of a month's diff
set (0809, 0910, 1011, 1112) is a chunk of one article. A chunk that opens with
"Title. " starts an article; the chunks after it continue that article and open
mid-sentence. Every chunk is labelled with its article's title.

An article is held out when a hash of its title falls below --holdout-per-mille
out of 1000. The rule depends only on the title, so an article that changed in
several months is held out in all of them, its revisions included. Titles with
more than --max-group chunks in a month are never held out, so that a title the
parser merged by mistake cannot fill the held-out set.

- <out_dir>/<month>/val.bin: that month's held-out chunks, leaving out any chunk
  already in an earlier month's val.bin, shuffled with a fixed seed.
- <out_dir>/<month>/train.bin: every other chunk of the month, shuffled with a
  fixed seed, leaving out any chunk whose exact text is in some month's val.bin
  and any chunk with at least --near-dup of its 13-token windows in some month's
  val.bin. The second rule catches copies the title rule misses: a continuation
  chunk attached to the wrong title, or the same text cut at other boundaries.

Files are GPT-2 uint16 tokens with end-of-text before each chunk, as in
prepare_fineweb.py. Probe CSVs are copied to <out_dir>/probes/<month>_{changed,
unchanged}.csv (0801-0901 -> 0809, and so on). Counts go to <out_dir>/stats.json;
src/check_overlap.py measures what val shares with train.
"""
import argparse
import hashlib
import json
import os
import re
import shutil
import sys
from collections import Counter

import numpy as np
import pyarrow.csv as pacsv
import tiktoken

sys.path.append(os.path.dirname(os.path.abspath(__file__)))  # append: never shadow the standard library
from check_overlap import BLOCK, ngram_hashes  # noqa: E402

MONTHS = {"0809": "0801-0901", "0910": "0901-1001", "1011": "1001-1101", "1112": "1101-1201"}
# A ". " right after one of these does not end a title: "St. Louis", "J. R. R. Tolkien", "U.S. Route 1".
ABBREV = re.compile(r"(?:^|[\s(])(?:[A-Z]|St|Ste|Dr|Mr|Mrs|Ms|Jr|Sr|Inc|Co|Corp|Ltd|No|Nos|Vol|vs|Mt|Ft|Gen|"
                    r"Rev|Prof|Sgt|Capt|Lt|Col|Gov|Sen|Rep|Ave|Blvd|Rd|[A-Z]\.[A-Z](?:\.[A-Z])*)$")
MAX_TITLE = 150
MAX_TITLE_WORDS = 12


def title_of(text):
    """The article title if this chunk starts an article, else None."""
    if not text:
        return None
    c = text[0]
    if not ((c.isalpha() and c.isupper()) or c.isdigit() or (c in "\"'(" and len(text) > 1 and not text[1].isspace())):
        return None
    for m in re.finditer(r"\. ", text[:MAX_TITLE + 2]):
        cand = text[:m.start()]
        if not ABBREV.search(cand):
            # A long first "sentence" is a continuation chunk that happens to open with a capital.
            return cand.strip() if 0 < len(cand.split()) <= MAX_TITLE_WORDS else None
    return None


def held_out(title, per_mille):
    h = int.from_bytes(hashlib.blake2b(title.encode(), digest_size=8).digest(), "little")
    return h % 1000 < per_mille


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("raw_dir")
    ap.add_argument("out_dir")
    ap.add_argument("--holdout-per-mille", type=int, default=8)
    ap.add_argument("--max-group", type=int, default=500)
    ap.add_argument("--near-dup", type=float, default=0.25)
    ap.add_argument("--ngram", type=int, default=13)
    ap.add_argument("--min-val-tokens", type=int, default=200_000)
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--seed", type=int, default=1234)
    a = ap.parse_args()

    enc = tiktoken.get_encoding("gpt2")
    eot = enc.eot_token
    data, stats = {}, {}
    for month in MONTHS:
        src = os.path.join(a.raw_dir, "TWiki_Diffsets", f"wikipedia_{month}_gpt2.csv")
        texts = pacsv.read_csv(src, parse_options=pacsv.ParseOptions(newlines_in_values=True)
                               ).column("text").to_pylist()
        texts = [t for t in texts if t]
        titles, cur, starts = [], None, 0
        for t in texts:
            tt = title_of(t)
            if tt is not None:
                cur, starts = tt, starts + 1
            titles.append(cur if cur is not None else "")
        size = Counter(titles)
        hold = np.array([bool(t) and size[t] <= a.max_group and held_out(t, a.holdout_per_mille) for t in titles])
        toks, lens = [], []
        for i in range(0, len(texts), 4096):
            for t in enc.encode_ordinary_batch(texts[i:i + 4096], num_threads=a.threads):
                arr = np.array([eot] + t, dtype=np.uint16)
                toks.append(arr)
                lens.append(len(arr))
        keys = [hashlib.blake2b(x.tobytes(), digest_size=12).digest() for x in toks]
        data[month] = (toks, keys, hold)
        stats[month] = {"chunks": len(texts), "article_starts": starts, "titles": len(size),
                        "held_out_titles": len({t for t, h in zip(titles, hold) if h}),
                        "largest_title_groups": size.most_common(5)}
        print(month, {k: v for k, v in stats[month].items() if k != "largest_title_groups"}, flush=True)
        del texts, titles

    val_keys = set()
    val_idx = {}
    for month, (toks, keys, hold) in data.items():
        idx = []
        for i in np.flatnonzero(hold):
            if keys[i] not in val_keys:
                val_keys.add(keys[i])
                idx.append(i)
        val_idx[month] = idx

    V = np.unique(np.concatenate([ngram_hashes(data[m][0][i], a.ngram) for m in data for i in val_idx[m]]))
    for month, (toks, keys, hold) in data.items():
        rng = np.random.default_rng(a.seed)
        tr = [i for i in range(len(toks)) if not hold[i] and keys[i] not in val_keys]
        dropped = int((~hold).sum()) - len(tr)
        # near-duplicates of val: share of each candidate chunk's n-grams that occur in val
        offs = np.concatenate([[0], np.cumsum([len(toks[i]) for i in tr])])
        cat = np.concatenate([toks[i] for i in tr])
        hits, tot = np.zeros(len(tr)), np.zeros(len(tr))
        for s in range(0, len(cat), BLOCK):
            h, pos = ngram_hashes(cat[s:s + BLOCK + a.ngram - 1], a.ngram, positions=True)
            cid = np.searchsorted(offs, pos + s, side="right") - 1
            j = np.minimum(np.searchsorted(V, h), len(V) - 1)
            hit = V[j] == h
            hits += np.bincount(cid[hit], minlength=len(tr))
            tot += np.bincount(cid, minlength=len(tr))
        near = hits >= a.near_dup * np.maximum(tot, 1)
        near_tokens = int(sum(len(toks[i]) for i, x in zip(tr, near) if x))
        tr = [i for i, x in zip(tr, near) if not x]
        del cat
        out = os.path.join(a.out_dir, month)
        os.makedirs(out, exist_ok=True)
        n = {}
        for split, idx in (("val", val_idx[month]), ("train", tr)):
            idx = np.array(idx)[rng.permutation(len(idx))]
            tmp = os.path.join(out, f"{split}.bin.tmp")
            with open(tmp, "wb") as f:
                for i in idx:
                    toks[i].tofile(f)
            os.replace(tmp, os.path.join(out, f"{split}.bin"))
            n[split] = (len(idx), int(sum(len(toks[i]) for i in idx)))
        assert n["val"][1] >= a.min_val_tokens, f"{month}: val has only {n['val'][1]} tokens"
        stats[month].update({"val_chunks": n["val"][0], "val_tokens": n["val"][1],
                             "train_chunks": n["train"][0], "train_tokens": n["train"][1],
                             "train_chunks_dropped_as_val_duplicates": dropped,
                             "train_chunks_dropped_as_val_near_duplicates": int(near.sum()),
                             "train_tokens_dropped_as_val_near_duplicates": near_tokens})
        print(month, {k: stats[month][k] for k in ("val_chunks", "val_tokens", "train_chunks", "train_tokens",
                                                     "train_chunks_dropped_as_val_duplicates",
                                                     "train_chunks_dropped_as_val_near_duplicates",
                                                     "train_tokens_dropped_as_val_near_duplicates")}, flush=True)

    pdir = os.path.join(a.out_dir, "probes")
    os.makedirs(pdir, exist_ok=True)
    for month, probe_name in MONTHS.items():
        for kind in ("changed", "unchanged"):
            shutil.copy(os.path.join(a.raw_dir, "twiki_probes", f"{probe_name}_{kind}.csv"),
                        os.path.join(pdir, f"{month}_{kind}.csv"))
    stats["settings"] = vars(a)
    with open(os.path.join(a.out_dir, "stats.json"), "w") as f:
        json.dump(stats, f, indent=2)


if __name__ == "__main__":
    main()
