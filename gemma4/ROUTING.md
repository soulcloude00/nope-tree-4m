# Learning which Gemma pages to read

Can a better estimate of dense attention improve the model at the same page
budget? The [first trial](../results/gemma4_calibration.json) improved retrieval
on a dense trajectory. With 64 remote pages, the sparse model's predictions
became slightly worse. We kept the new rule opt-in.

## What changes

We froze the 31B Persona text model. [The ranker](routing.py) fits six
coefficients per global layer and KV head, 240 parameters in total. Four
features are the maximum and mean gaps from the best eligible score, computed
over grouped query heads for both box scores and signed-mean scores. Two more
encode negative log distance in pages and negative log absolute page number.
Only the first query of a tile and completed, visible remote pages enter the
ranking. The sink, local window, parent search and full 512-channel attention
are unchanged. RoPE stays in the model. No answer keys or external search
index are available to the ranker.

We used four disjoint 32,768-token windows at the start of WikiText-103 train.
For every 128th position after the first 8,192 tokens, we recomputed a dense
causal softmax for offsets 0, 8, 16 and 24 of a 32-token tile. Scores use the
frozen model's BF16 queries and keys and a float32 softmax. We average attention
mass over the four offsets and query heads sharing each KV head. Later rows
serve only as offline targets. Training minimizes cross-entropy over eligible
remote pages, weighted by the teacher's remote mass. Adam took 120 steps at
0.08 per layer. The [runner](calibrate.py) logs teacher processing separately.

## Held-out comparison

We reserved three consecutive WikiText-103 test windows of lengths 32,768,
65,536 and 65,536. The flat index covers all their pages. For the first
comparison, both rules see identical queries and keys from the dense model.
For each sampled tile and KV head, we sum teacher mass on selected remote pages
and divide the sum across all 43,520 observations by total eligible remote
mass. Oracle selection uses the teacher mass itself and is unavailable online.

| Remote pages | Nearest | Original | Learned | Oracle |
| ---: | ---: | ---: | ---: | ---: |
| 32 | 16.61% | 20.97% | 23.73% | 31.49% |
| 64 | 27.76% | 33.82% | 37.20% | 45.28% |

Remote pages account for 74.22% of the sampled dense mass. Including all
fixed local and sink positions, total coverage at 64 pages moved from 50.88%
to 53.39%. The oracle ceiling at this budget was 59.39%. A single shared
page list limits achievable coverage even with perfect ranking.

For the second comparison each model computes its own hidden states. We
score the next token at 1,088 positions, one per sampled tile, across the
same three documents. Lower negative log likelihood (NLL) and lower KL
divergence from the dense vocabulary distribution are better. Agreement
counts equal top predictions. Timings include hidden-state sampling hooks and
exclude the final vocabulary projection. The dense trajectory also collects
attention queries, so its timing is unsuitable as a matched speed baseline.

| Method | NLL, nats | KL, nats | Agreement with dense | Block time, H100 |
| --- | ---: | ---: | ---: | ---: |
| Dense | 5.680 | 0 | 1,088 | — |
| Original, 64 | 6.043 | 1.097 | 674 | 36.502 s |
| Learned, 64 | 6.109 | 1.109 | 659 | 36.501 s |
| Original, 32 | 6.232 | 1.445 | 620 | 32.832 s |
| Learned, 32 | 6.227 | 1.425 | 609 | 32.696 s |

At 32 pages, NLL and KL improved slightly while top-token agreement fell.
Neither comparison establishes that learned selection preserves model quality
at half the budget. The observations within a document are dependent. These
data do not measure question answering, a fine-tuned checkpoint or transfer
to four million tokens.

## Reproduce

The JSON contains coefficients, timings, hashes and per-layer totals. The
GPU job requires the local checkpoint described in the [Gemma guide](README.md).

```sh
python -m pytest -q gemma4/test_routing.py
python -m gemma4.routing_summary results/gemma4_calibration.json
export MODEL_VOLUME
GEMMA_TIMEOUT=900 GEMMA_CPUS=4 GEMMA_RAM_MIB=49152 modal run --detach --write-result /tmp/calibration.json eval_gemma4_modal.py::run --model "$MODEL_PATH" --experiment calibrate
```

For research use, construct a sparse `Context` with `TreeConfig(votes=True)`,
then call `gemma4.routing.install(model, report["weights"])` before prefill.
Creating a new context reconstructs the wrappers and clears the calibration.
Do not change coefficients midway through a cached history.
