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

## Does the missing mass matter?

In a [second experiment](../results/gemma4_sampling.json) we left the
coefficients frozen and changed how the 64 remote pages were used.
[The sampler](sampling.py) keeps the highest-ranked pages and partitions
the *remaining* eligible page IDs into disjoint groups in chronological
order. A deterministic hash of the head, visible page boundary and group
chooses one page in each group. If a group has $w$ pages, we add
$\log w$ to every attention logit on its chosen page. Ranked, sink and
local pages keep weight one. This changes the estimated softmax denominator
as well as the contribution of distant values.

With a truly uniform draw in each group, the expected unnormalized weighted
sum would equal the full sum, conditional on the ranked set. The ratio of two
such estimates can still be biased. We use fixed pseudorandom choices shared
across queries, with no unbiasedness guarantee. The number of sampled pages
is bounded by the budget. A binary search over removed ranks avoids
enumerating the complement. With `sample=0` the runner uses the original path.

We scored 1,088 next tokens in three disjoint validation windows of the same
lengths as before. The validation split was separate from both training and
the earlier test. Timings include all layers and hidden-state collection on
one H100, excluding the vocabulary projection. Methods rotated within a
window. The dense run did not record queries. For 1, 4 and 32 queries per
tile, relative L2 errors of the weighted Triton output against an explicit
BF16 implementation were all below 0.0028 on a separate random input.

| Ranked + sampled | Ranking | Weighted | NLL | KL from dense | Agreed / 1,088 | Block time |
| --- | --- | --- | ---: | ---: | ---: | ---: |
| All | Dense | — | 5.664 | 0 | 1,088 | 70.92 s |
| 64 + 0 | Original | — | 5.989 | 1.111 | 694 | 36.05 s |
| 64 + 0 | Learned | — | 6.073 | 1.105 | 698 | 35.93 s |
| 48 + 16 | Learned | No | 6.024 | 1.093 | 692 | 36.23 s |
| 48 + 16 | Learned | Yes | 5.944 | 0.775 | 763 | 36.35 s |
| 48 + 16 | Original | Yes | 5.977 | 0.803 | 762 | 36.16 s |
| 32 + 32 | Learned | Yes | **5.874** | **0.698** | **798** | 36.15 s |
| 24 + 8 | Learned | Yes | 6.051 | 1.033 | 722 | 32.76 s |

The 32 + 32 variant increased agreement by 9.56 percentage points and
reduced mean KL by 37.2% versus the original 64-page rule. The NLL gain
came from the two longer inputs. On the 32K window NLL rose from 5.739
to 6.003. At 48 + 16, weighting helped more than changing the ranking.
These are exploratory, correlated measurements. There was no 32 + 32
untrained control in this sweep. The result does not isolate a training
benefit or establish improved answers at 4M.

```sh
python -m pytest -q gemma4/test_sampling.py
python -m gemma4.routing_summary results/gemma4_sampling.json
export MODEL_VOLUME
GEMMA_TIMEOUT=720 GEMMA_CPUS=4 GEMMA_RAM_MIB=49152 modal run --detach --write-result /tmp/sampling.json eval_gemma4_modal.py::run --model "$MODEL_PATH" --experiment sampling
```

The [driver](correction.py) imports the archived first-trial weights.
For the 32 + 32 variant use `TreeConfig(fused=True, offload_after=0,
sliding_kernel=True, mapped=True, sample=32)` and install those weights
before processing the history. Sampling requires the raw projection archive.

## Do the predictions improve actual answers?

We froze the 32 + 32 choice above, then wrote [new questions](answers.py)
with different wording, entities, locations, near matches and arithmetic.
Four seeds each gave five independent questions on the same 65,536-token
history. We skipped 850,000 rows of WikiText-103 train before drawing
disjoint windows. The model received no annotations or excerpts. We
rotated method order on one H100 with the same BF16 weights. Each method
read the history once in chunks of 2,048. Sparse methods used one route
per 32 prefix tokens and a separate route per question token. Each
question started at the end of the original prefix. We decoded greedily
for at most 40 tokens, trimmed whitespace and required an exact match.

| Prefix method | Ordered codes | Chain | Update | Code | Absent | Exact | Median prefix |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Dense | 4 | 3 | 4 | 4 | 4 | 19/20 | 29.10 s |
| Original 64 | 0 | 2 | 1 | 3 | 4 | 10/20 | 14.10 s |
| Original 32 + weighted 32 | 0 | 0 | 2 | 0 | 4 | 6/20 | 14.13 s |
| Learned 32 + weighted 32 | 0 | 3 | 2 | 1 | 4 | 10/20 | 14.16 s |

Each task column counts correct responses out of four. The [trial records](../results/gemma4_answer_validation.json)
include all timings and answer hashes. Prefix times include initial kernel
compilation on first use. The four timings per method are descriptive.
For the original sparse router the first prefix took 20.20 seconds.

Learning improved the weighted variant on this small set, yet it only
tied the original 64-page router. Relative to the original, it gained
two answers and lost two. None of the sparse variants solved an ordered
three-code question. The lower validation KL did not predict better
overall exact match. We retain the original defaults. [The separate
archive test](SEARCH.md#new-questions-without-retuning) uses the same
questions at 4M with short prompts and a host index.

```sh
python -m pytest -q gemma4/test_answers.py
export MODEL_VOLUME
GEMMA_TIMEOUT=780 GEMMA_CPUS=4 GEMMA_RAM_MIB=49152 modal run --detach --write-result /tmp/answers.json eval_gemma4_modal.py::run --model "$MODEL_PATH" --experiment answers
```

## Reusing the sparse prefix and reading all keys at answer time

In the [paired follow-up](../results/gemma4_reference_check.json), each 65,536-token
history ran **once** through the same sparse model with 2,048-token chunks. We kept
the uncompressed BF16 keys and values on the H100. Both branches inherited the same
prefix. One selected remote pages independently for each question token and used
sparse decode. The other read every cached key in the ten global layers for every
question and generated token. The 50 local layers kept their sliding windows.
Both used greedy decoding with a 40-token cap. The trial alternated branch order.

| Readout | Original 20 | Fresh 20 | All exact | Median first | Median finish | Peak GiB |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Sparse | 9 | 11 | 20/40 | 68 ms | 201 ms | 65.50 |
| Full through answer | 17 | 14 | 31/40 | 174 ms | 385 ms | 69.50 |

The full read gained twelve answers and lost one. It recovered 7/8 ordered
bindings versus 2/8, 4/8 chains versus 3/8, 8/8 updates versus 6/8, 4/8 calculations
versus 1/8 and the same 8/8 absent records. **All four fresh calculations still
failed.** Across four new histories, the net gain was three answers.

The first prefill took 17.40 seconds. The next seven had a median of 12.02 seconds.
Answer times start with the tokenized question already on the device and exclude
building the prefix. Peak PyTorch allocation includes the model and prefix.
The first four prefix digests match the previous test. That test measured 19/20
for fully dense execution and used a different storage path for the sparse
comparisons. Here even the full read inherits approximate prefix representations.
No dense reference was collected for the fresh panel.

This path needs resident KV and no position compression. It gives no estimate
of the time to read all four million keys from a host archive. The same job ran
a separate [text search experiment](SEARCH.md#following-references) and the
command there reproduces both comparisons.

## Faster reads from a resident prefix

We [repeated the 40 questions](../results/gemma4_readout_kernels.json) on one H100.
All eight 65,536-token prefix hashes matched the previous run. Each prefix was
computed once with sparse attention. Three implementations then read every
visible key for the question and throughout greedy decoding. The test rotated
their order after warming all three. Each question had a 40-token limit.

| Full read | Exact | Median first | Median finish | Total for 40 answers | Peak allocated GiB |
| --- | ---: | ---: | ---: | ---: | ---: |
| SDPA | 31/40 | 174 ms | 383 ms | 29.93 s | 69.49 |
| Grouped SDPA | 31/40 | 117 ms | 333 ms | 27.61 s | 65.58 |
| Split by key range | 31/40 | 69 ms | 187 ms | 17.15 s | 65.60 |

[Grouped SDPA](readout.py) folds the heads sharing a KV head into the query
rows, repeating the causal mask instead of the KV tensors. The [Triton
kernel](../hssa_core.py) also splits the keys into 2,048-token ranges and
merges the partial outputs according to their softmax weights. Against
FP32 attention on the same stored inputs, the largest relative L2 error in
nine checks was 0.00284. These checks include 512-dimensional BF16 Gemma
and 256-dimensional FP8 Qwen caches, with a partial final key range.

The split implementation reduced median time to the first token by 61%
and total time for all answers by 43% versus SDPA. **All decoded answer
hashes and lengths matched**, including the nine failures. Hashes use
decoded text after trimming surrounding whitespace. Floating-point logits
can still differ. These are repeated questions, with prefix construction
and model load excluded. The 4M host archive was not used.

To opt in, set `ctx.read_kernel = "split"` on a resident BF16 tree context
and use `branch(..., mode="through", limit=40)` as in [the driver](answers.py).
This path needs CUDA, Triton and a suffix of at most 512 tokens. The portable
alternative uses `"grouped"`. The default remains `"sdpa"`.

```sh
python -m pytest -q gemma4/test_answers.py gemma4/test_tree.py
export MODEL_VOLUME
GEMMA_TIMEOUT=420 GEMMA_CPUS=4 GEMMA_RAM_MIB=49152 modal run --detach --write-result /tmp/kernels.json eval_gemma4_modal.py::run --model "$MODEL_PATH" --experiment kernels
```
