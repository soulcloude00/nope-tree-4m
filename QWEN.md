# Full-model Qwen3.5-4B experiments

These runs use the original weights, one request at a time, and no training. The 4M experiment
times transformer computation from a tokenized prompt already on the device to the first greedy
prediction. Total time includes greedy decoding through the stop token. Model load, first-run
compilation, tokenization and service overhead are excluded. Times use wall clocks synchronized
across all participating devices. The warm-up uses a separate 65,536-token prompt.

## Four million tokens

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

## Reproduce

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
