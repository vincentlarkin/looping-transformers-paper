# Do Looped Transformers Forget More?

Code, training logs and results for a study of catastrophic forgetting in
looped (weight-shared) transformers under continual pretraining. The paper is
forthcoming; a link will be added here.

A looped transformer runs the same stack of layers several times per forward
pass, so it gets the depth of a large model from the parameters of a small one.
This study asks whether that weight sharing changes how much a language model
forgets when it keeps training on new data.

## Setup

Three GPT-2-style models (d = 768, 12 heads, context 1024, pre-LN, tied
embeddings, GPT-2 tokenizer):

| Arm | Unique layers | Loops | Params (non-embedding) | Compute per token |
|---|---|---|---|---|
| A: dense, same parameters as B | 3 | 1 | 60.7M (21.2M) | 1/4 of B |
| B: looped | 3 | 4 | 60.7M (21.2M) | 1× |
| C: dense, same compute as B | 12 | 1 | 124.4M (85.0M) | 1× |

1. **Pretraining.** 1B tokens of FineWeb-Edu (sample-10BT), seeds 0, 1 and 2,
   at each arm's best peak learning rate from a 200M-token check: 2.4e-3 for A,
   1.2e-3 for B and C.
2. **Continual phase.** Four months of English Wikipedia edits from TemporalWiki
   (August to December 2021), trained in order, 50M tokens per month, with the
   AdamW state carried over from pretraining. Whole articles are held out by a
   hash of their title, and training chunks that overlap the held-out set are
   removed.
3. **Measures.** *Forgetting* is the rise in FineWeb-Edu validation loss over
   the continual phase. *Learning* is the drop in loss on the held-out Wikipedia
   articles. All losses are in nats per token.

## Results

Main condition: continual peak rate 3e-4, no replay, mean ± sd over three
seeds.

| Arm | Start FineWeb-Edu loss | Forgetting, 3 months | Forgetting, 4 months | Learning, 4 months |
|---|---|---|---|---|
| A: dense, 3 layers | 3.624 ± 0.005 | 0.627 ± 0.004 | 0.667 ± 0.005 | 0.576 ± 0.009 |
| B: looped, 3 layers × 4 | 3.605 ± 0.002 | 0.749 ± 0.044 | 0.830 ± 0.130 | 0.607 ± 0.003 |
| C: dense, 12 layers | 3.427 ± 0.005 | 0.836 ± 0.022 | 0.984 ± 0.144 | 0.545 ± 0.003 |

Each arm at a quarter of its own pretraining peak rate. A was pretrained at
twice the rate of B and C, so 3e-4 is only an eighth of its peak.

| Arm | Continual peak rate | Forgetting, 3 months | Forgetting, 4 months | Learning, 4 months |
|---|---|---|---|---|
| A: dense, 3 layers | 6e-4 | 0.788 ± 0.015 | 0.820 ± 0.026 | 0.561 ± 0.009 |
| B: looped, 3 layers × 4 | 3e-4 | 0.749 ± 0.044 | 0.830 ± 0.130 | 0.607 ± 0.003 |
| C: dense, 12 layers | 3e-4 | 0.836 ± 0.022 | 0.984 ± 0.144 | 0.545 ± 0.003 |

- At the same continual rate, forgetting after three months orders A < B < C in
  every seed.
- B learns the most at every rate. At 1e-4 (seed 0) it learns as much as A does
  at 3e-4 and forgets less.
- With each arm at a quarter of its own pretraining rate, B forgets no more than
  A after three months in any seed, and learns more in every seed.
- In two runs (B seed 1, C seed 0) FineWeb-Edu loss rose a further 0.2–0.3 in
  the second half of the last month, with no loss spike or skipped step. That
  rise is most of the seed spread at four months, so three-month numbers are
  reported alongside.
- Replaying 25% FineWeb-Edu data cuts forgetting to about 0.1 in all three arms
  (seed 0) without reducing learning.
- Earlier Wikipedia months are not forgotten: their loss keeps falling while
  later months are trained.

![Loss curves](results/figures/curves.png)

![Forgetting against learning](results/figures/tradeoff.png)

![Forgetting by relative rate](results/figures/relative_rate.png)

All conditions:

| Arm | Peak rate | Rate / pretraining peak | Replay | Seeds | Forgetting, 3 months | Forgetting, 4 months | Learning, 4 months |
|---|---|---|---|---|---|---|---|
| A | 1e-4 | 1/24 | 0 | 1 | 0.381 | 0.440 | 0.553 |
| A | 3e-4 | 1/8 | 0 | 3 | 0.627 ± 0.004 | 0.667 ± 0.005 | 0.576 ± 0.009 |
| A | 6e-4 | 1/4 | 0 | 3 | 0.788 ± 0.015 | 0.820 ± 0.026 | 0.561 ± 0.009 |
| A | 1e-3 | 0.42 | 0 | 1 | 0.895 | 0.901 | 0.544 |
| A | 3e-4 | 1/8 | 0.25 | 1 | 0.092 | 0.095 | 0.592 |
| B | 1e-4 | 1/12 | 0 | 1 | 0.469 | 0.533 | 0.585 |
| B | 3e-4 | 1/4 | 0 | 3 | 0.749 ± 0.044 | 0.830 ± 0.130 | 0.607 ± 0.003 |
| B | 1e-3 | 0.83 | 0 | 1 | 1.076 | 1.149 | 0.576 |
| B | 3e-4 | 1/4 | 0.25 | 1 | 0.110 | 0.112 | 0.623 |
| C | 1e-4 | 1/12 | 0 | 1 | 0.473 | 0.547 | 0.538 |
| C | 3e-4 | 1/4 | 0 | 3 | 0.836 ± 0.022 | 0.984 ± 0.144 | 0.545 ± 0.003 |
| C | 1e-3 | 0.83 | 0 | 1 | 1.028 | 1.035 | 0.480 |
| C | 3e-4 | 1/4 | 0.25 | 1 | 0.102 | 0.101 | 0.565 |

The study is small: 60–124M parameters, 1B pretraining tokens, one continual
stream, three seeds for the main condition and one for the rate sweep and
replay. B is a plain looped model, without input injection or residual scaling.

## Repository

- `src/train.py`: model and pretraining. `src/continual.py`: continual phase.
- `src/prepare_fineweb.py`, `src/prepare_temporalwiki.py`: data preparation.
- `src/run_queue.py`: runs the whole study in order (rate check, pretraining,
  continual runs); safe to stop and rerun. `src/run_arm.sh` and
  `src/run_continual.sh` start single runs.
- `src/analyze.py`: computes every reported number from the logs and writes the
  tables and figures. `src/loop_probe.py`, `src/check_overlap.py` and
  `src/final_eval.py` are the extra checks.
- `runs/<run>/config.json` and `runs/<run>/log.jsonl`: settings and full
  training and evaluation logs of every run (pretraining `A-s0` … `C-s2`, rate
  checks `lr-*`, continual runs `cl-*`). `runs/analysis.json` holds every
  metric. `runs/loop-B-s*.json` and `runs/overlap-*.txt` are the loop-probe and
  overlap results.
- `results/figures/`: the figures above.
- Model checkpoints are not included here.

## Reproducing

Python 3, one CUDA GPU (runs used an 8 GB RTX 2080 Super with fp16 and
`torch.compile`, about 4.5 GPU-days in total).

```
python -m venv .venv && .venv/bin/pip install -r requirements.txt
```

Data: FineWeb-Edu `sample/10BT` shards 000 and 001 into `data/fineweb-edu-raw/`,
and the unzipped `TWiki_Diffsets/` and `twiki_probes/` from the Hugging Face
dataset `seonghyeonye/TemporalWiki` into `data/temporalwiki-raw/`. Then:

```
.venv/bin/python -I src/prepare_fineweb.py data/fineweb-edu-raw data/fineweb-edu
.venv/bin/python -I src/prepare_temporalwiki.py data/temporalwiki-raw data/temporalwiki-clean
.venv/bin/python -I src/run_queue.py
```

To recompute the numbers and figures from the logs in this repository, without
training:

```
.venv/bin/python -I src/analyze.py --runs runs --out results
```

## Use of AI tools

We used Claude (Anthropic) tooling, such as the Claude Code harness, in working
with this project: to write the initial training and analysis code, to monitor
the experiments, and in first draft. The research question is the author's, as
are the decisions on the design and on the claims of the paper, and the author
takes full responsibility for its contents. Every number in the paper is
produced from the training logs by the released final analysis script.

## Data and license

Code is under the MIT License (see `LICENSE`). Training data:
[FineWeb-Edu](https://huggingface.co/datasets/HuggingFaceFW/fineweb-edu)
(ODC-By 1.0) and
[TemporalWiki](https://huggingface.co/datasets/seonghyeonye/TemporalWiki),
built from English Wikipedia. The logs in `runs/` contain losses and settings,
not training text.
