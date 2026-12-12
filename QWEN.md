# Full-model Qwen3.5-4B experiments

These runs use the original weights, one request at a time, and no training. The 4M experiment
times transformer computation from a tokenized prompt already on the device to the first greedy
prediction. Total time includes greedy decoding through the stop token. Model load, first-run
compilation, tokenization and service overhead are excluded. Times use wall clocks synchronized
across all participating devices. The warm-up uses a separate 65,536-token prompt.

## Matched full-model dense comparison

The two orders below are the primary 4M speed comparison. Each pair ran on the same three
H200s with the same BF16 weights, **BF16 resident KV**, layer partition, 32,768-token chunks,
prompt, YaRN configuration and generation settings. All 32 layers process every position.
The sparse path uses a 64-page remote budget, the reference index with strict selection,
a full-history read on the last 65 prompt rows and sparse decode. Neither path uses the
optional pointwise fusion. Dense attention uses PyTorch FlashAttention with native GQA and
a lower-right causal mask for each rectangular suffix. The dense path skips index construction.
The common harness still reserves leaf buffers, so its peak is specific to this implementation.

| Run | Sparse prefill | Dense prefill | Ratio | Sparse through answer | Dense through answer |
| --- | ---: | ---: | ---: | ---: | ---: |
| [82, sparse first](results/qwen4m_dense_matched.json) | 36.062 s | 1,642.154 s | 45.54× | 37.475 s | 1,643.018 s |
| [311, dense first](results/qwen4m_dense_reversed.json) | 34.783 s | 1,635.868 s | 47.03× | 36.143 s | 1,636.686 s |
| Mean | 35.423 s | 1,639.011 s | **46.27×** | 36.809 s | 1,639.852 s |

Both methods returned both ordered answers exactly, with 20 generated tokens per request.
The ratio of summed times was **44.55×** through completion. After the first prediction,
the sparse method was slower, averaging 1.387 s versus 0.841 s. Peak allocated memory on the
busiest device was 57.096 GB sparse and 56.281 GB dense. The speedup at this length comes
from prefill. It does not predict short-message latency, server throughput, accuracy on
other tasks or speed relative to another vendor's system.

[The rectangular mask check](results/qwen_dense_check.json) used 65 rows and 2,051 keys
against explicit FP32 attention, with maximum absolute difference below 0.00058.
[The BF16 pipeline test](results/qwen_bf16_parity.json) compared the sparse model before
and after partitioning. These controls establish mask alignment and pipeline consistency
on the checked inputs. Sparse and dense hidden states can differ throughout the model.

```sh
QWEN_GPU=H200:3 modal run --detach eval_4m_modal.py::strict_codes --cuts 11,22 --seeds 82 --individual 65 --dense-suffix --compare-dense
QWEN_GPU=H200:3 modal run --detach eval_4m_modal.py::strict_codes --cuts 11,22 --seeds 311 --individual 65 --dense-suffix --compare-dense --reverse
```

## Earlier FP8 experiments at four million tokens

Each [prompt](long_probe.py) places three six-digit codes at 15%, 50% and 85% depth. The two seeds
change the codes in a repeated background. Both answers must match the expected order and format.
This is a retrieval diagnostic with two prompts from one template. It does not measure reasoning
or generalize to arbitrary documents.

Qwen3.5-4B uses 24 recurrent layers and eight global layers. We run all 32 layers on every token.
At 4M the configuration uses YaRN factor 16, 32,768-token chunks, BF16 weights, GPU-resident E4M3
KV, strictly causal NoPE routing, 64 remote pages, beam 64, 16 preceding local pages, one sink,
two query heads per program and individual routing of the final 32 prompt tokens. The environment
uses NVIDIA H200, PyTorch 2.15.0+cu132, Transformers 5.26.0 and batch size one.

| Execution | Seed 82 prefill | Seed 311 prefill | Mean prefill | Mean GPU-seconds | Exact |
| --- | ---: | ---: | ---: | ---: | ---: |
| [One H200](results/qwen4m_strict.json) | 91.892 s | 89.476 s | 90.684 s | 90.684 | 2/2 |
| [Three H200s](results/qwen4m_pipeline.json) | 36.779 s | 34.253 s | 35.516 s | 106.548 | 2/2 |

The three-stage pipeline assigns decoder layers [0,11), [11,22) and [22,32) to separate GPUs.
Each stage consumes consecutive chunks in order, with its own recurrent state and KV buffers.
On the warm-up prompt, [all logits matched](results/qwen_pipeline_parity.json) the unsplit model
at 32,768, 65,535 and 65,536 tokens. The two configurations used separate allocations. The observed
2.55× latency improvement cost 17.5% more GPU-seconds. The largest per-device allocation dropped from
82.145 to 32.519 decimal GB. GPU-seconds here mean reserved GPU count times prefill seconds. This
metric excludes initialization and does not estimate electricity or FLOPs.

The [instrumented run](results/qwen4m_profile.json) sampled one 32,768-token chunk per 524,288
tokens with CUDA events. Summed over eight samples, sparse attention modules took 27.2%, recurrent
modules 30.9%, and MLPs 31.4% of chunk time. The remainder includes normalization and residual work.
The final 32 individual queries took 1.86 s. These measurements motivate optimizing the entire model.

### Fused normalization and SwiGLU

Within one H200 allocation, we reversed order on the second seed. Only the input and post-attention
RMSNorm and the pointwise SwiGLU product change. The recurrent normalization stays on the Transformers
path because an experimental fusion exceeded our 0.002 relative L2 tolerance. On [the retained kernel
checks](results/qwen_pointwise_check.json), the largest BF16 RMSNorm difference was 0.0078125. The MLP
outputs matched on the test tensor. The [four trial records](results/qwen4m_pointwise.json) include
memory, output counts and answers.

| Path | Mean prefill | Mean time through answer | Correct prompts |
| --- | ---: | ---: | ---: |
| Reference | 90.193 s | 91.094 s | 2/2 |
| Fused | 80.081 s | 80.924 s | 2/2 |

The reduction in prefill time and GPU-seconds was 11.2% on these two inputs. Timing ratios from
this experiment and the separate three-GPU experiment cannot simply be multiplied.

## Native-context pilot

The [pilot](results/qwen_ruler_audit.json) tests 12 NVIDIA RULER tasks with three samples per task
at requested length 131,072, seed 42. Scores are unweighted means of the upstream task scores.
The router is flat at this length because there are fewer than 4,096 pages. The final-read variant
uses dense attention for the last 65 prompt queries and restores sparse attention during generation.
The dense control averaged 78.47%, strict routing 43.47% and the final read 71.81%. Results are
exploratory. The final read recovered several single-key and multi-key tasks but scored 0% on
qa_2 versus 33.33% for dense. Timing includes first-use compilation and the original dense mask
implementation. Use the separate warmed comparison for performance claims.

## Reproduce the initial measurements

The Modal runs use paid research GPUs. The following commands can be run separately.

```sh
python -m pytest -q test_qwen_cache.py test_causal_routing.py test_score_probes.py gemma4
modal run --detach eval_4m_modal.py::strict_codes --seeds 82,311
modal run --detach eval_4m_modal.py::strict_codes --profile --seeds 82
modal run --detach eval_4m_modal.py::strict_codes --paired --seeds 82,311
QWEN_GPU=H200:3 modal run --detach eval_4m_modal.py::strict_codes --cuts 11,22 --seeds 82,311
modal run --detach eval_controlled_ablation_modal.py::run_controlled_128k --audit --num-samples 3
```

## Incremental indexing and lower-memory readout

The reference cache updates leaf extrema but rebuilds all parent summaries and repacks all
visible boxes on each chunk. With a fixed chunk length this repeats work quadratic in the
number of chunks. The [packed index](incremental_tree.py) writes a completed node once,
retains the unfinished tail at each level, and reads strided views of the preallocated
storage. When a parent straddles the causal boundary, the router descends its complete
children directly. With fixed tile, page and beam sizes, this gives linear total index
maintenance and O(N log N) search. The KV archive still grows linearly with input length.

In these runs the last 65 prompt queries read the entire cache. The small suffix has linear
cost in prompt length. Generated tokens resume sparse routing. The [E4M3 scan](qwen_kernels.py)
converts keys and values in registers, then combines partial results by softmax mass.
[Short rectangular checks](results/qwen_fp8_readout_check.json) compare it with BF16 attention
on the same quantized entries. Relative L2 error was below 0.0032 for 1, 32 and 65 rows.
These checks do not measure quantization error relative to the original BF16 entries.

| Execution with fused pointwise kernels | Chunk | Index | Mean prefill | Mean GPU-seconds | Max GB per GPU | Exact |
| --- | ---: | --- | ---: | ---: | ---: | ---: |
| [One H100](results/qwen4m_h100.json) | 16,384 | Rebuilt | 85.538 s | 85.54 | 80.203 | 2/2 |
| [Two H100s](results/qwen4m_two_h100.json) | 32,768 | Rebuilt | 51.895 s | 103.79 | 56.179 | 2/2 |
| [One H200](results/qwen4m_index_pair.json) | 16,384 | Rebuilt | 81.698 s | 81.70 | 80.203 | 2/2 |
| [Same H200](results/qwen4m_index_pair.json) | 16,384 | Incremental | 79.227 s | 79.23 | 77.613 | 2/2 |
| [Three H200s](results/qwen4m_fast_pipeline.json) | 32,768 | Incremental | 29.160 s | 87.48 | 31.547 | 2/2 |

The paired H200 index comparison reversed order between seeds. The new index reduced prefill
time by 3.0% and peak allocation by 2.59 decimal GB. A request for one H100 in this experiment
was assigned an H200. All labels reflect the hardware reported by PyTorch. Other rows are from
separate allocations. Actual memory requirements also include reserved buffers and the CUDA
runtime. The three-H200 setup produced the first prediction after 30.347 and 27.973 seconds.
Time through the 20-token answers averaged 30.272 seconds. Relative to the one-H200 incremental
run, this bought 2.72× lower latency at 10.4% more GPU-seconds, with different chunk sizes.
[Partition checks](results/qwen_fast_parity.json) compare the unfused single-device reference
with the unfused pipeline on a different prompt before enabling the pointwise kernels.

```sh
python -m pytest -q test_incremental_tree.py test_causal_routing.py test_qwen_cache.py
QWEN_GPU=H100 modal run --detach eval_4m_modal.py::strict_codes --fused --dense-suffix --individual 65 --scan-fp8 --chunk 16384
QWEN_GPU=H100:2 modal run --detach eval_4m_modal.py::strict_codes --cuts 16 --fused --dense-suffix --individual 65 --scan-fp8
QWEN_GPU=H200 modal run --detach eval_4m_modal.py::strict_codes --fused --dense-suffix --individual 65 --scan-fp8 --chunk 16384 --index-pair
QWEN_GPU=H200:3 modal run --detach eval_4m_modal.py::strict_codes --cuts 11,22 --fused --dense-suffix --individual 65 --scan-fp8 --incremental
```

## Native-context evaluation with all 13 RULER tasks

These tests use the original Qwen3.5-4B checkpoint without YaRN, one H200, BF16 weights
and cache, the same fused pointwise operations on all paths, and 10 synthetic samples per
task at a requested 131,072 tokens (seed 97). The runner uses the
[NVIDIA RULER generator and scoring code](https://github.com/NVIDIA/RULER/tree/db43f92ff634bbce1c33d1fb15858aec4bba509a),
the base task template and Qwen's chat template with thinking disabled. The primary run
appends the supplied answer continuation after the chat template. Generation is greedy
and follows the task-specific limits. We also ran the original chat format without the
continuation. The hashes of token IDs before the continuation and references agree across
all 13 tasks. The runs used different GPU allocations.

Each score is a macro-average of the task scores. Some tasks award partial credit. Ratios
divide summed dense time by summed method time within a run. Input lengths, generated token
counts and individual scores are available in the linked files. The estimates exclude
model load, prompt preparation and first warm-up. Answers can have different lengths.

| Protocol | Method | Score | Prefill | Through answer | Prefill ratio | Total ratio |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| [With continuation](results/qwen_ruler_prefixed.json) | Dense | 96.92% | 816.22 s | 917.89 s | 1.00× | 1.00× |
| With continuation | Last 65 | 87.19% | 323.42 s | 468.23 s | 2.52× | 1.96× |
| With continuation | Last 512 and answer | 88.12% | 327.26 s | 429.70 s | 2.49× | 2.14× |
| [Without continuation](results/qwen_ruler_readout.json) | Dense | 83.85% | 799.36 s | 973.03 s | 1.00× | 1.00× |
| Without continuation | Last 65 | 76.79% | 318.01 s | 553.03 s | 2.51× | 1.76× |
| Without continuation | Last 512 and answer | 80.28% | 321.81 s | 508.41 s | 2.48× | 1.91× |

The last-65 method switches back to sparse attention during generation. The last-512
method reads all cached keys and values during the suffix and generation. For a prompt of
N tokens, S suffix tokens and G generated tokens, the additional work scales as
O((S + G)N + G²). The prefix remains sparse and errors in its stored values can persist.

With the continuation, last-512 beat dense on one example, tied on 108 and lost on 21.
The 95% paired bootstrap interval for the mean score difference was −12.42 to −5.23 points,
conditional on these tasks. The largest differences were common-word extraction (38% vs
100%), multi-value retrieval (77.5% vs 100%) and the first QA task (60% vs 80%).
Variable tracking scored 100% for all three methods with the continuation and 0% for all
three without it. The results are sensitive to prompt formatting and generation limits.

```sh
modal run --detach --write-result /tmp/ruler.json eval_controlled_ablation_modal.py::run_controlled_128k --readout --prefixed --num-samples 10 --seq-len 131072 --seed 97
python summarize_readout.py results/qwen_ruler_prefixed.json
python summarize_readout.py results/qwen_ruler_readout.json
```

## Probes in varied prose

Three disjoint token windows from the WikiText-103 training split provide background text.
We insert three independent sets of synthetic records, one set per prompt. Each seed creates
a key-value retrieval question, a variable chain and a cross-file calculation. The nine
examples at one million tokens are development tests. The runner retains lengths, digests
and scores without redistributing the corpus. All runs use FP8 resident KV, original BF16
weights, 4× YaRN at one million tokens and a strict sparse prefix.

| One-million-token experiment | Ordered bindings | Tracking | Code | Exact |
| --- | ---: | ---: | ---: | ---: |
| [32 independent final queries](results/qwen_prose_1m.json) | 0/3 | 0/3 | 0/3 | 0/9 |
| [Last 512 and answer](results/qwen_prose_1m.json) | 2/3 | 3/3 | 0/3 | 5/9 |
| [Same readout with 16 remote pages](results/qwen_prose_1m.json) | 0/3 | 3/3 | 0/3 | 3/9 |
| [Incremental index control](results/qwen_prose_focus_1m.json) | 1/3 | 3/3 | 0/3 | 4/9 |
| [Causal lexical bias +4](results/qwen_prose_focus_1m.json) | 0/3 | 3/3 | 0/3 | 3/9 |
| [Causal lexical bias +8](results/qwen_prose_focus_1m.json) | 0/3 | 0/3 | 0/3 | 0/9 |
| [Repeat of incremental control](results/qwen_prose_replay_1m.json) | 2/3 | 3/3 | 0/3 | 5/9 |
| [Verbatim excerpt replay](results/qwen_prose_replay_1m.json) | 3/3 | 3/3 | 0/3 | 6/9 |

The two repetitions of the incremental control differed on one binding prompt despite
identical input digests. Tiny differences can affect greedy decoding. These runs cannot
attribute that change to a specific kernel. The lexical bias adds to the attention scores
of pages matching rare terms after the corresponding query token becomes visible. Both
strengths hurt performance and remain experimental. Replay keeps every input token and
inserts excerpts before the question. It changes the model input, so we report it separately.
Its retrieval time is stored separately from the model timings.

```sh
modal run --detach --write-result /tmp/prose.json eval_realworld_modal.py::prose --length 1000000 --variants individual32,readout512,reduced16
modal run --detach --write-result /tmp/bias.json eval_realworld_modal.py::prose --length 1000000 --variants readout512,focus4,focus8 --incremental
modal run --detach --write-result /tmp/replay.json eval_realworld_modal.py::prose --length 1000000 --variants readout512,replay --incremental
```
