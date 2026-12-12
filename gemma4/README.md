# Causal routing on Gemma 4 31B Persona

This experiment changes the inference algorithm with the original BF16 weights. It uses a single text
sequence. The model has 50 sliding layers and ten global layers. Each global layer shares a K/V
projection across the two normalizations. At four million positions a BF16 archive of those projections
uses 163.84 GB in host memory across ten layers. The corresponding separate K and V tensors would
require 327.68 GB. The values exclude model weights, allocator overhead and temporary buffers.

The router finds both invariant bands from the model frequencies. It scores the first query of each
32-token tile in 384 dimensions, subtracts the best score within each query head, and takes the maximum
within each group. One quarter of the 64-page retrieval budget is reserved for similarity to mean key
signs. This heuristic can promote repeated features and miss singletons. Sinks, 16 preceding local pages
and the current page are added separately. The selected-page softmax uses all 512 channels.
For distances beyond half the native context, key rotation uses a smooth compression. With excess
distance x beyond that threshold h, the position advances by floor(x²/(h+x)). This loses positional
resolution. It does not extend the checkpoint's training horizon.

On shorter prompts the fused kernel can use cached rotated keys and normalized values directly.
For host offload the runner reuses immutable projections from the preceding chunk, transfers missing
pages once per KV head, and reconstructs the two norms and partial rotation in one Triton pass.
Incomplete pages are excluded from reuse. The last 32 queries can each choose their own remote
pages. This avoids relying on a single tile representative across the final question.

## Matched measurements

One H100 80 GB per experiment, PyTorch 2.9.1+cu128 and Transformers 5.23.0. A single process alternated
dense SDPA and sparse on the same model. Six paired trials used three synthetic prompts twice, once
per order. Batch size was one with 256-token prefill chunks. Timing excludes model load, tokenization,
warmup and any service overhead. Decode measures eight steps after the initial prediction, including
work after a stop token. Answers are scored up to the first stop. Repetitions measure timing variability.

| Prompt | Path | Prefill to logits | Decode ms/step | Peak allocated GiB | Correct trials |
| --- | --- | ---: | ---: | ---: | ---: |
| 40,960 | Dense | 17.95 s | 82.04 | 63.89 | 6/6 |
| 40,960 | Resident sparse | 12.33 s | 60.73 | 61.73 | 6/6 |
| 98,304 | Dense | 69.30 s | 132.87 | 71.81 | 6/6 |
| 98,304 | Host sparse | 44.10 s | 76.49 | 59.60 | 4/6 |

The [resident trials](../results/gemma4_resident_40960.json) and [host trials](../results/gemma4_staged_98304.json)
used tiled routing through the end. The paired 95% t intervals for mean prefill seconds saved were
5.30–6.30 and 23.80–27.56 respectively. Both host failures were the same two-hop question.
[Replaying the last chunk](../results/gemma4_tail_98304.json) with individual final queries
recovered Kyoto and kept the two other correct answers. On the two-hop prompt the final 256 tokens
took 3.03 s versus 0.23 s. That follow-up changes chunking and numerical execution along with routing.
It was chosen after inspecting the failure. The synthetic cases use repeated background text and
cannot establish general quality parity.

## Reproduce

Use an existing Modal volume with a local Transformers checkpoint. Each Modal run incurs GPU charges.
Set MODEL_VOLUME and MODEL_PATH to the volume name and the checkpoint's path relative to that volume.

```sh
python -m pytest -q gemma4 test_causal_routing.py test_score_probes.py
python -m gemma4.summarize results/gemma4_resident_40960.json fused
python -m gemma4.summarize results/gemma4_staged_98304.json staged
export MODEL_VOLUME
modal run eval_gemma4_modal.py::run --model "$MODEL_PATH" --experiment fused --length 40960
modal run eval_gemma4_modal.py::run --model "$MODEL_PATH" --experiment staged --length 98304
modal run eval_gemma4_modal.py::run --model "$MODEL_PATH" --experiment tail --length 98304
modal run --detach eval_gemma4_modal.py::run --model "$MODEL_PATH" --length 4000000 --seed 82
```

The long run processes every prompt token. It generates up to 64 tokens after reading three synthetic
codes at depths of 15%, 50% and 85%. Exact match requires all three codes in order. The index probe
is an independent synthetic test of a single layer and cannot demonstrate model recall.

## Independent final queries in the full timed path

The [new 98,304-token run](../results/gemma4_individual_98304.json) includes the extra work in
prefill, with all other model weights and task definitions unchanged. It uses its own contemporary
dense baseline because host-transfer and GPU timings vary between allocations.

| Path | Prefill | Decode ms/step | Peak allocated GiB | Correct trials |
| --- | ---: | ---: | ---: | ---: |
| Dense | 71.19 s | 134.60 | 71.80 | 6/6 |
| Host sparse with 32 final independent queries | 64.93 s | 140.12 | 59.60 | 6/6 |

Median prefill was 1.096× faster. Sparse won all six prefill comparisons and lost all six decode
comparisons. Paired 95% t intervals for dense minus sparse were 3.34 to 9.73 seconds for prefill and
−6.30 to −2.19 ms per step for decode. The three questions had already been used to select the change.
These are regression tests. Unseen questions are needed to assess generalization.

```sh
modal run eval_gemma4_modal.py::run --model "$MODEL_PATH" --experiment individual --length 98304
python -m gemma4.summarize results/gemma4_individual_98304.json individual
```

## Four-million-token Persona run

[One completed model run](../results/gemma4_long.json) with seed 82 produced the exact ordered
three-code answer at 4,000,000 input tokens on one H100 80 GB. The 31B model processed every
position with its original BF16 weights. The 256-token runner took 4,276.619 s to the first
prediction and peaked at 65.606 GiB of allocated GPU memory. The BF16 projection archive alone
needed 163.84 GB of host RAM plus space for the output reserve. See the [prefill trace](../results/gemma4_prefill.json).

The clock starts after local checkpoint load and prompt construction and includes the first-use
compilation inside the model. The run establishes capacity and successful retrieval for one prompt
with repeated text. It provides no estimate of general 4M accuracy. The matched dense controls
above stop inside the model's native context.

## Reducing the cost of the sliding layers

The optional [window kernel](window.py) builds the union of pages intersecting each query tile
and applies both the lower and upper bounds separately to every row. It retains the 1,024-position
window and original scale. Against FP32 SDPA with the same BF16 inputs, the [four shape checks](../results/gemma4_window.json)
had relative L2 errors below 0.0018. One test crosses an unaligned left edge.

[Three 32,768-token prompts](../results/gemma4_tune_32768.json) used four settings each in rotated
order on the same H100. All cases included the 32 individual final queries. Every setting answered
all three correctly. Values are medians of the three prompts.

| Chunk | Sliding attention | Prefill (s) | Decode (ms/step) | Peak allocated (GiB) |
| ---: | --- | ---: | ---: | ---: |
| 256 | Masked SDPA | 16.183 | 76.65 | 59.40 |
| 1,024 | Masked SDPA | 10.644 | 73.97 | 61.26 |
| 1,024 | Window kernel | 9.999 | 74.44 | 61.25 |
| 2,048 | Window kernel | 9.800 | 73.91 | 63.57 |

Larger chunks account for most of the gain. These are comparisons among sparse implementations.
The faster long runner also flattens the tile and head-group dimensions when scoring shared root
boxes and caps reusable device pages at 4,096 per layer. Its second ending streams every archived
projection through an online softmax for the last prompt rows. The key rotation uses a single
distance-compression anchor at the start of the suffix. Generated tokens then resume sparse routing.

```sh
modal run --detach eval_gemma4_modal.py::run --model "$MODEL_PATH" --experiment tune --length 32768
modal run --detach eval_gemma4_modal.py::run --model "$MODEL_PATH" --experiment fast --length 4000000 --chunk 2048
```
