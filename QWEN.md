# Full-model Qwen3.5-4B experiments

The inference comparisons use the original weights, one request at a time. A separate
[checkpoint audit](#what-did-the-earlier-training-change) tests the original training runs.
The matched 4M experiment
times transformer computation from a tokenized prompt already on the device to the first greedy
prediction. Total time includes greedy decoding through the stop token. Model load, first-run
compilation, tokenization and service overhead are excluded. Times use wall clocks synchronized
across all participating devices. The matched run warms up on a separate 65,536-token prompt.

The speed and quality results depend strongly on the input. Both sparse and dense runs
answered the two repeated-text prompts exactly. On [varied prose at 4M](#four-million-tokens-of-varied-prose),
the sparse model with full readout answered one of nine questions exactly. These experiments
used different hardware configurations, cache precision and prompts.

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

### Which pages help at 128K?

We [screened four tasks](results/qwen_ruler_screen_97.json) after inspecting weaknesses
in the seed-97 results. The input and reference hashes, lengths and individual reference
scores match the original continuation run on those tasks. Each variant reads all keys
for the last 512 prompt tokens and during generation. The three expanded variants add
up to 64 pages of 64 tokens each to the reference budget. Uniform sampling takes the
middle page of each of 64 equal intervals in the distant region, then removes duplicate
pages. The local variant keeps 80 preceding pages (5,120 tokens) instead of 16, with the
same 64 remote pages.

| Method | Multi-key 2 | Multi-value | QA 1 | Common words | Mean | Prefill | Through answer |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Reference | 90% | 77.5% | 60% | 38% | 66.38% | 98.19 s | 130.42 s |
| 128 remote pages | 90% | 85% | 70% | 71% | 79.00% | 107.23 s | 139.31 s |
| 64 extra uniform pages | 90% | 85% | 60% | 80% | 78.75% | 107.45 s | 146.31 s |
| 80 preceding pages | 100% | 82.5% | 70% | 95% | 86.88% | 107.81 s | 140.73 s |

The local variant scored higher on 14 examples, tied on 26 and lost on none.
It gained 20.50 percentage points and took 9.8% longer for prefill and 7.9% longer
through the answer. The 95% paired bootstrap interval was +13.00 to +29.25 points.
Task selection and method selection both used these results, so this interval is
descriptive. We chose the local variant for a fresh evaluation across all tasks.

### Fresh RULER comparison

The [seed-211 evaluation](results/qwen_ruler_local_211.json) used the same continuation
protocol, with 10 examples per task and 120,805–131,045 actual input tokens. Every
task's combined hash of prompt tokens and references differed from seed 97. The
three methods shared the same inputs, generation limits and H200 allocation.

| Method | Score | Prefill | Through answer | Prefill ratio vs dense | Total ratio vs dense |
| --- | ---: | ---: | ---: | ---: | ---: |
| Dense | 95.38% | 817.53 s | 922.49 s | 1.00× | 1.00× |
| 16 preceding pages | 87.94% | 327.97 s | 442.15 s | 2.49× | 2.09× |
| 80 preceding pages | 90.94% | 357.21 s | 467.14 s | 2.29× | 1.97× |

Expanding the local window gained 3.00 points across all 13 tasks (95% paired
bootstrap interval +1.50 to +4.69, 10,000 resamples within tasks). It improved 11
examples, tied on 118 and lost on one. The entire gain came from common-word
extraction (64% to 93%) and multi-value retrieval (72.5% to 82.5%). Prefill took
8.9% longer and total time rose 5.7% relative to the smaller window.

The larger window still trailed dense by 4.45 points (95% paired interval for
local minus dense −6.96 to −2.15). It tied on 116 examples and lost on 14. On
the second QA task both sparse methods scored 40% versus 70% for dense. These
intervals condition on this task mix and one seed.

```sh
modal run --detach --write-result /tmp/screen.json eval_controlled_ablation_modal.py::run_controlled_128k --readout --prefixed --num-samples 10 --seq-len 131072 --seed 97 --coverage screen
modal run --detach --write-result /tmp/local.json eval_controlled_ablation_modal.py::run_controlled_128k --readout --prefixed --num-samples 10 --seq-len 131072 --seed 211 --coverage local
python summarize_readout.py results/qwen_ruler_screen_97.json
python summarize_readout.py results/qwen_ruler_local_211.json
python summarize_readout.py results/qwen_ruler_local_211.json --baseline readout512
```

## LongBench v2 with a 131,072-token cap

The [primary evaluation](results/qwen_longbench_v2.json) includes all 503 rows in dataset
order using the [zero-shot template](https://github.com/THUDM/LongBench/blob/2e00731f8d0bff23dc4325161044d0ed8af94c1e/prompts/0shot.txt)
and the Qwen chat template with thinking disabled. Both methods receive the same prompt.
If it exceeds 131,072 tokens, we keep equal lengths from the beginning and end to retain
the question and choices. Across the 205 capped examples, the model sees 26.87 million
of 117.97 million input tokens (22.8%). The omitted middle may contain essential evidence.

One H200 runs both methods with BF16 weights and cache. After warm-up, we alternate
order by example. The sparse path reads the full cache for the final 512 input tokens
and all generated tokens. The model generates greedily for up to 128 tokens. We parse
the direct answer and count an unparseable response as wrong.

| Input | Examples | Dense correct | Sparse correct | Prefill ratio | Through-answer ratio |
| --- | ---: | ---: | ---: | ---: | ---: |
| Fits in full | 298 | 95 | 94 | 1.79× | 1.49× |
| Middle removed | 205 | 70 | 67 | 2.51× | 2.21× |
| All | 503 | 165 (32.80%) | 161 (32.01%) | 2.23× | 1.87× |

Sparse prefill took 843.32 s in total versus 1,877.35 s for dense and finished faster
on 490 examples. Through the answer, sparse took 1,182.44 s versus 2,216.45 s and
finished faster on 483 examples. Both methods generated 10,783 tokens in aggregate.

Sparse won on 11 examples, tied on 477 and lost on 15. The accuracy difference was
−0.80 percentage points with a 95% paired bootstrap interval of −2.78 to +1.19 points
(20,000 resamples, exact two-sided McNemar p = 0.557). This interval includes both
lower and higher accuracy. It does not establish equivalent quality.

Each method had 58 unparseable responses. They overlapped on 56 examples and all
reached the generation limit. On long-dialogue history understanding, each method
had 22 unparseable responses and only three correct answers out of 39.

### Diagnostic with one forced choice

The [constrained evaluation](results/qwen_longbench_forced.json) appended
`The correct answer is (` to the prompt and selected the highest logit among the
single-token choices A–D. We matched the dataset fingerprint, template revision,
example IDs and labels to the primary evaluation. Each prompt grew by five tokens
before truncation. The same 205 examples reached the cap, which now excludes five
more tokens from the middle. Both the input and the output rule changed.

| Method | Correct | Newly correct | Of those, previously unparseable | Previously correct, now wrong | Total time |
| --- | ---: | ---: | ---: | ---: | ---: |
| Dense | 181/503 (35.98%) | 20 | 18 | 4 | 1,829.61 s |
| Sparse | 176/503 (34.99%) | 20 | 19 | 5 | 831.25 s |

The forced choice eliminated unparseable answers. On long-dialogue history
understanding, dense answered 6/39 correctly and sparse 7/39. Across all tasks
sparse won 13 times, tied 472 times and lost 18 times. The difference was
−0.99 points (95% paired interval −3.18 to +1.19, exact McNemar p = 0.473).
The dense-to-sparse time ratio was 2.20× for this single-token comparison,
which measures almost entirely prefill. The direct-answer run remains the primary result.

```sh
modal run --detach --write-result /tmp/longbench.json eval_realworld_modal.py::longbench --length 131072 --count 503
modal run --detach --write-result /tmp/forced.json eval_realworld_modal.py::longbench --length 131072 --count 503 --forced
python summarize_longbench.py results/qwen_longbench_v2.json --forced results/qwen_longbench_forced.json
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

### Four million tokens of varied prose

The [4M run](results/qwen_prose_4m.json) used three new sequential WikiText-103
windows after skipping 500,000 rows. The seeds were 293, 647 and 971. One H200 ran the
full model with BF16 weights, a GPU-resident FP8 cache, the incremental index and
16× YaRN. Each prompt had a 56-token answer limit. Both methods read all keys on
the last 512 input rows and during generation. The linked method also inserts
eight 80-token excerpts and separators immediately before the question, adding 678
tokens. We alternated method order and kept all nine cases. There is no paired
4M dense control on these prompts.

| Method | Ordered bindings | Tracking | Code | Exact | Mean prefill | Mean through answer including retrieval |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Original prompt | 0/3 | 1/3 | 0/3 | 1/9 | 79.68 s | 80.29 s |
| Linked excerpts | 2/3 | 0/3 | 1/3 | 3/9 | 79.96 s | 81.93 s |

Prefill measures the model alone. The linked path took 80.38 s through the answer
plus 1.55 s for index construction, excerpt search, prompt assembly and input transfer.
Comparing the expected string's SHA-256 hash with the saved answer hash reproduces
all 18 exact-match flags. Linked excerpts recovered three answers and lost the one
tracking answer the original prompt got right.

We reconstructed the records using [the prompt generator](long_probe.py) and Qwen's
tokenizer. All 27 records were 16–23 tokens long and began at the center of a copied
80-token excerpt. Formatting may make these starts easy to locate. Each excerpt
plus separator took 83 tokens and the question suffix took 27–37. That places 22
of the 27 copied records inside the final 512 query rows. The others remain available
as keys. Even when all three copied records fell inside the final 512 rows, only
two of four answers were correct. These small counts cannot isolate the cause.

```sh
modal run --detach --write-result /tmp/prose4m.json eval_realworld_modal.py::prose --length 4000000 --seeds 293,647,971 --variants readout512,linked --incremental --skip-rows 500000
```

## Host cache and repeated turns

[The adapter](qwen35_hssa.py) uses the same strict, incremental index for both
KV placements. On the host path, one physical address combines the KV head
and page ID. A GPU kernel reads unique pages directly from pinned host memory
into a compact GPU buffer. One query tile skips the deduplication sort.
The control gathers the same bytes with CPU indexing before copying to the GPU.
Both use the same staged attention kernel, logical page IDs and causal mask.

### Single layer on an L4

[Six warm trials](results/qwen_offload_l4.json) measured one global attention
layer with synthetic BF16 inputs, FP8 cache, 16 query heads, four KV heads,
width 256, 64 remote pages and 16 preceding local pages. The 131,072-token
run used eight chunks of 16,384 and a 16-step decode. We rotated the order
of all three methods. At 4M we populated keys and values for all four million
positions and alternated the two transfer methods on identical 16-step
continuations. No 4M prefix attention was timed on the L4.

| Median | Resident GPU | Host gather and copy | Mapped host reads | Host speedup |
| --- | ---: | ---: | ---: | ---: |
| 131,072 prefill | 336 ms | 857 ms | 506 ms | 1.69× |
| 131,072 decode per step | 1.75 ms | 6.11 ms | 3.46 ms | 1.77× |
| 4M decode per step | — | 7.04 ms | 4.15 ms | 1.70× |

Every measured output tensor matched the resident FP8 control exactly.
Resident KV plus a duplicate host copy coexisted for this single-layer test.
It excludes model projections and the other 31 layers.

### All 32 layers on one L40S

[Full-model trial](results/qwen_offloaded_chat.json) on one L40S with 96 GiB of host
RAM, the base BF16 model, E4M3 KV, 16× YaRN, strict routing and 16,384-token
chunks. PyTorch 2.15.0+cu132 and Transformers 5.26.0. The routing budget matches
the layer test. Each measurement starts from device input IDs and includes all
model layers. Both methods generated the correct 20-token response on each
repeated-background probe. The order was reversed on the second prompt.

| 131,072 tokens | Staged first | Mapped first | Staged finish | Mapped finish |
| --- | ---: | ---: | ---: | ---: |
| Seed 82 | 9.951 s | 9.566 s | 14.853 s | 10.751 s |
| Seed 311 | 10.068 s | 9.599 s | 11.371 s | 10.770 s |
| Mean | 10.010 s | 9.582 s | 13.112 s | 10.760 s |

The ratios of sums are 1.04× to the first token and 1.22× through the
answer. The initial warmup used mapped reads on a shorter prefix. The first
staged decode was unusually slow. The second pair alone gives 1.06× through
the answer. These two prompts do not estimate steady-state throughput.

### One 4M conversation on that L40S

A fresh WikiText-103 background after skipping 650,000 rows contained synthetic
records and distractors from [the alternate conversation generator](long_probe.py),
seed 1723. The **same token-identical 4,000,000-token prefix** supported all
five questions. With mapped reads, prefill alone took **473.96 seconds** and
peaked at **12.97 GB** in PyTorch GPU allocations. The eight host KV buffers
used 65.57 GB and the GPU boxes used 1.63 GB, including 2,048 spare positions.
The older L40S report gave 326.39 s and 15.24 GB on a different prompt
and software path. There is no paired transfer speedup at 4M.

Each branch restores the recurrent state and unfinished index nodes and reuses
the completed pages. A second pass over the first question reproduced the
first sparse answer hash after all other turns. The full scan visits every
cached key on the question, one global layer at a time, then decodes sparsely.
An FP8 suffix check against BF16 attention on 2,051 keys and 65 query rows
gave 0.00322 relative L2 error.

| Method | Correct | Median first | Median finish | Peak GPU GB | Correct tasks |
| --- | ---: | ---: | ---: | ---: | --- |
| Sparse, 32 rows per tile | 1/5 | 94 ms | 214 ms | 10.21 | Absent |
| Independent question rows | 1/5 | 201 ms | 264 ms | 10.43 | Absent |
| Full scan of question | 1/5 | 5,175 ms | 6,361 ms | 18.71 | Absent |
| Sparse prefix with excerpt replay | 1/5 | 189 ms | 313 ms | 10.37 | Tracking |
| Short prompt with excerpts | 3/5 | 101 ms | 198 ms | 10.22 | Bindings, tracking, update |

The three unchanged prompts per task shared identical suffix hashes. The
two excerpt methods changed the input. They used up to eight 44-word
passages, including all 11 annotated records across the four answerable
questions. The short prompts used 863 tokens at the median, including 256
recent tokens. The table adds measured search and prompt assembly times
to the two excerpt rows. Tokenization of the background took 9.74 s.
The separate 113 MB search index took 3.33 s to build.

All responses used greedy decoding with a cap of 40 tokens. The medians
include errors and early stops. The slowest first token for ordinary sparse
routing took 1.84 s, so 94 ms is not a latency guarantee. The short prompts
were tested first, with the same long-context cache allocation in place.
A larger test with more histories is needed to establish generalization.

### Reproduction and access

The Modal runs below are billable. The local tests check shapes, address
mapping, prefix isolation, capacity, sequence state and all archived answer
hashes. Neither command deploys a server.

```sh
python -m pytest -q test_offload.py test_qwen_cache.py test_incremental_tree.py
modal run --detach --write-result /tmp/layer.json diag_cpu_kv.py::diag
modal run --detach --write-result /tmp/chat.json eval_realworld_modal.py::offloaded_chat
```

For an existing single-user model, patch once with `offload_config()` and call
`enable_cpu_offload_kv_cache(model, max_len, incremental=True, mapped=True)`.
Create `OffloadedSession(model)`, call `remember(prefix_ids)` and pass **only
the new suffix** to `generate(ids, max_new=40, stop={tok.eos_token_id})`.
Both tensors are shaped `[1, tokens]`. Calling `generate` multiple times
branches from the same saved history. It never promotes answers into the
prefix. The session must exclusively own the buffers. The [experimental
HTTP server](serve_modal.py) starts a new session on every request and has
no built-in authentication. It reports whether the historical checkpoint
was present. A deployed server with that checkpoint uses different weights
from these base-model trials.

## What did the earlier training change?

The original training examples placed the records in the same order as the expected
answers. A model could return the values in document order without following the
requested order. In the [32K audit](results/qwen_order_audit.json), two sets of three
named values each appeared at 15%, 50% and 85% depth in two different arrangements.
We saved these four prefixes and asked for all six orders of the three records.
Each row below uses the same 24 questions, with only two independent sets of values.

| Weights | Attention | Pairs correct | All three pairs | Requested order | Literal exact |
| --- | --- | ---: | ---: | ---: | ---: |
| Base | Dense | 72/72 | 24/24 | 23/24 | 22/24 |
| Base | Sparse | 72/72 | 24/24 | 23/24 | 23/24 |
| 32K checkpoint | Sparse | 71/72 | 23/24 | 23/24 | 23/24 |
| Final 128K checkpoint | Sparse | 71/72 | 23/24 | 23/24 | 23/24 |
| 30-step KL polish | Sparse | 72/72 | 24/24 | 23/24 | 23/24 |

Every method followed the requested order on all four questions matching document
order and on 19 of the other 20. Training showed no gain on this test. These short,
repeated-background prompts tell us little about recall at four million tokens.
We used BF16 weights, E4M3 KV, 16× YaRN, greedy decoding and a 48-token cap on
one L40S. Sparse runs used the same strict 64-page router with 16 preceding pages.
The audit verifies that the final and 128K files hold identical attention tensors.
The older checkpoint step counters restart between jobs. They cannot be summed
as if each file represented an independent training run.

The [new sampler](qwen_training.py) independently permutes the requested order
and record placement, inserts complete records and draws unique variable names.
New training runs use the strict router and save under `qwen35-4b-hssa-strict`.
Warm starts preserve available metrics and sampler state, restart the optimizer
and schedule, and keep the base attention weights for the teacher. None of the
checkpoints above were trained with this revised sampler.

The audit requires the historical attention checkpoints on the training volume.
It evaluates existing weights and incurs GPU charges.

```sh
python -m pytest -q test_qwen_training.py test_score_probes.py
modal run --detach --write-result /tmp/order.json eval_paper_modal.py::order_audit
```
