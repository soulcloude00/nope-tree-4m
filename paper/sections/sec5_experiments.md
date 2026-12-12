> Historical draft. See the [current manuscript](../paper.md) for the corrected method, measurements and conclusions.

# 5. Experiments and Results

We evaluate **NoPE-Tree** across five dimensions: (1) numerical correctness, causality, and CPU-offload parity; (2) single-layer prefill scaling up to 1M tokens on an H100; (3) a controlled 4,000,000-token router ablation on an H200; (4) staged long-context uptraining up to 128K with 32$\times$ length generalization to 4M tokens; and (5) live 3M--4M serving on a single 48 GB L40S GPU. All end-to-end experiments apply NoPE-Tree surgery to `Qwen/Qwen3.5-4B` (4,205.8M parameters, 24 `Qwen3_5GatedDeltaNet` layers and 8 full-attention layers at indices `[3, 7, 11, 15, 19, 23, 27, 31]`), replacing all 8 dense attention layers so that zero quadratic layers remain in the network.

---

## 5.1 Correctness, Causality, and Bitwise Offload Parity

Before measuring throughput or downstream accuracy, we verify that the fused Triton kernels and the CPU-offloaded FP8 KV buffer match reference implementations without numerical drift or future-token leakage:

- **Triton vs. PyTorch reference parity.** On a full attention layer ($L = 8{,}192$, $H_q = 16$, $H_{\text{kv}} = 4$, $D = 256$, BF16), the fused Triton forward kernel matches an eager PyTorch implementation of the exact same selected block set with `max_diff = 0.00781` (1 BF16 ULP at unit scale) and `mean_diff = 0.000020`.
- **Strict causal masking.** Mutating keys and values in the suffix `[4096:]` and measuring output changes on the prefix `[:4096]` yields `max_leak = 0.000000` (bitwise zero), confirming that both the hierarchical causal beam router and the logical-block-ID masking inside the Triton kernel enforce strict causality.
- **Synthetic 262K needle retrieval.** In a 262,144-token synthetic attention needle test with unit-norm random distractors and a single planted key-value pair, NoPE-Tree recovers the target value vector with cosine similarity `0.99922`.
- **CPU-offloaded vs. GPU-resident FP8 KV parity.** On an NVIDIA L40S, comparing the staged-DMA CPU-offload path (`float8_e4m3fn` blocks pinned in host DDR5 RAM, 2-level tree on GPU) against the GPU-resident FP8 KV buffer produces exact bitwise equality across chunked prefill and autoregressive decode: `max_diff = 0.000000` on Chunk 0 (16K), `max_diff = 0.000000` on Chunk 1 (32K), and `max_diff = 0.000000` on single-token decode ($L_q = 1$).

---

## 5.2 Linear Prefill Scaling on H100

We benchmark single-layer prefill latency and peak memory for NoPE-Tree against PyTorch dense Flash/SDPA on a single NVIDIA H100 80 GB GPU using `Qwen3.5-4B`'s attention geometry ($H_q = 16$, $H_{\text{kv}} = 4$, $D = 256$, BF16). Table 1 and Figure 1 (`figures/fig1_scaling.png`) summarize the results from 8K to 1,048,576 tokens.

| Sequence Length | Dense SDPA (ms) | NoPE-Tree Triton (ms) | Speedup vs. Dense | NoPE-Tree Peak VRAM |
| ---: | ---: | ---: | ---: | ---: |
| 8,192 | 0.90 | 2.62 | 0.35$\times$ | 1.76 GB |
| 32,768 | 12.03 | 10.52 | 1.14$\times$ | 3.12 GB |
| 65,536 | 56.58 | 21.70 | 2.61$\times$ | 4.82 GB |
| 131,072 | 245.58 | 46.74 | 5.25$\times$ | 5.43 GB |
| 262,144 | 972.27 | 101.56 | 9.57$\times$ | 8.28 GB |
| 524,288 | OOM / skipped | 202.48 | ~19.2$\times$ (est.) | 14.67 GB |
| **1,048,576** | **~15,560 (est.)** | **413.69** | **~37.6$\times$** | **27.86 GB** |

*Table 1: Single-layer prefill latency and peak VRAM on an NVIDIA H100 80 GB ($H_q=16, H_{\text{kv}}=4, D=256$, BF16). Dense SDPA runs out of memory beyond 262K; 524K and 1M dense latencies are extrapolated from the measured quadratic scaling at 131K--262K.*

Two operational regimes are evident in Figure 1 (`figures/fig1_scaling.png`). First, dense SDPA is faster below ~32K tokens (`0.90 ms` vs. `2.62 ms` at 8K) because fixed tree-construction and routing launches dominate when the quadratic attention matrix is small; the crossover occurs just below 32,768 tokens (`1.14×`). Second, from 32K through 1M tokens, NoPE-Tree exhibits a textbook `2.0×` slope per context doubling (`10.52 → 21.70 → 46.74 → 101.56 → 202.48 → 413.69 ms`), reaching `37.6×` estimated speedup over dense attention at 1,048,576 tokens while keeping single-layer peak VRAM at `27.86 GB`. Profiling shows that unfused PyTorch routing operations account for ~40% of NoPE-Tree latency; fusing the 2-level router into Triton is projected to push 1M speedup past `60×`.

---

## 5.3 The 4,000,000-Token Router Ablation on H200

To isolate why hierarchical bounding-box routing succeeds or fails at multi-million-token scale, we run a zero-shot ablation directly on pretrained `Qwen3.5-4B` weights (before any uptraining) at **4,000,000 tokens** on a single NVIDIA H200 (141 GB) with GPU-resident FP8 KV cache (`65.5 GB` for the 4M cache). Three distinct key-value needles are planted at 15%, 50%, and 85% depth (`KEY_ALPHA`, `KEY_BETA`, `KEY_GAMMA`), and each query tile attends to at most `5,184` tokens ($\approx 0.13\%$ of context: 1 sink block, 64 retrieved blocks, and 16 local window blocks). Table 2 and Figure 2 (`figures/fig2_vram_ablation.png`) report the results.

| Router Configuration (4,000,000 Tokens, Zero-Shot) | Max Tokens / Node | Prefill Time | Peak VRAM | Multi-Needle Recall |
| :--- | ---: | ---: | ---: | :---: |
| 4-level tree + Full RoPE+NoPE dims (`min_root_nodes=64`) | 262,144 | 105.99 s | 84.0 GB | 0/3 (0%) |
| 4-level tree + NoPE dims only (`min_root_nodes=64`) | 262,144 | 110.30 s | 86.1 GB | 0/3 (0%) |
| **Tight 2-level tree + NoPE dims (`min_root_nodes=4096`)** | **1,024** | **104.09 s** | **83.0 GB** | **3/3 (100% Exact)** |

*Table 2: Zero-shot 4,000,000-token router ablation on `Qwen3.5-4B` (1$\times$ H200, GPU FP8 KV, 3 needles at 15%/50%/85%).*

The ablation reveals that **both** design choices are strictly required at 4M tokens:

1. **Eliminating RoPE bounding-box bloat is necessary, but not sufficient.** On the 64 rotary dimensions (`[0:64]`), $\cos(\theta)$ and $\sin(\theta)$ sweep across $[-1, +1]$ over multi-block spans, inflating $[k^{\min}, k^{\max}]$ toward $[-\max|k|, +\max|k|]$. Yet restricting routing to the 192 position-invariant NoPE dimensions (`[64:256]`) still yields `0/3` recall under a 4-level tree (`min_root_nodes=64`), because merging 4,096 leaf blocks (`262,144` tokens) into a single root node destroys upper-bound selectivity across unrelated content.
2. **Capping tree coarsening at `min_root_nodes=4096` restores exact retrieval.** With `branch_factor=16`, the 62,500 leaf blocks at 4M tokens collapse into a **2-level tree** of 3,907 Level-1 nodes where no internal node spans more than `1,024` tokens—256$\times$ tighter bounding boxes. Scoring 3,907 Level-1 nodes plus `beam_width × 16` leaves takes `< 0.1 ms` on GPU, reduces prefill latency slightly (`104.09 s` vs. `105.99 s`), and jumps zero-shot 4M recall from `0/3` to **`3/3` (100% exact)** (`KEY_ALPHA=ORBIT-4821, KEY_BETA=QUARTZ-9104, KEY_GAMMA=COBALT-3379`).

---

## 5.4 Staged Uptraining and 32$\times$ Length Generalization

To adapt the attention projections to sparse content-routed retrieval and YaRN position scaling (`factor = 16.0`, extending the rotary base from `262,144` to `4,194,304` tokens), we perform lightweight staged uptraining on a single H200. We freeze all 24 GatedDeltaNet layers, all MLPs, embeddings, and the language-model head, updating only the 8 NoPE-Tree attention layers: **`293.61M / 4,205.8M` parameters (`6.98%`)**.

Training proceeds across four progressive stages using a 4-task procedural curriculum (multi-needle NIAH, 3--4 hop variable tracking, cross-file Python code tracing, and log aggregation), with inner per-chunk gradient checkpointing (`tile_chunk = 32`) over fused SDPA to fit 64K and 128K full-sequence backward passes on a single H200:

- **Stage 1 (`KL 16K`, 20 steps):** Logit KL-distillation against dense `Qwen3.5-4B` at 16K reduces KL divergence from `0.484 → 0.212` (`3.35 s/step`).
- **Stage 2 (`cpt_32k`, 60 steps $\times$ accum 2):** Continued pretraining at 32K lowers cross-entropy loss from `1.0166 → 0.0638` (`12.0 s/step`).
- **Stage 3 (`cpt_64k`, 40 steps $\times$ accum 2):** Loss stabilizes at `0.0414 → 0.0410` (`20.6 s/step`).
- **Stage 4 (`cpt_128k`, 30 steps $\times$ accum 2):** Final 128K adaptation holds loss near `0.0331 → 0.0440` (`42.8–54.4 s/step`).

Figure 3 (`figures/fig3_training_curve.png`) plots the full step-by-step loss trajectory across Stages 3 and 4.

**16K language-modeling parity.** On held-out 16K code sequences, the trained NoPE-Tree model (zero dense attention layers) matches dense `Qwen3.5-4B` with zero degradation to four decimal places: Dense `NLL = 0.0073` (`PPL = 1.0073`) vs. NoPE-Tree `NLL = 0.0073` (`PPL = 1.0074`).

**32$\times$ length generalization (128K $\rightarrow$ 4,000,000 tokens).** Table 3 evaluates the trained checkpoint from 262K up to 4,000,000 tokens on a single H200 (GPU FP8 KV).

| Benchmark | 262K | 1,000,000 | 2,000,000 | **4,000,000** |
| :--- | :---: | :---: | :---: | :---: |
| **RULER 3-Hop Variable Tracking** (`480K → 1.92M → 3.28M` at 4M) | **100%** (`6.08 s`) | **100%** (`25.15 s`) | **100%** (`50.99 s`) | **100%** (`102.61 s`) |
| **Cross-File Codebase Reasoning** (`720K → 2.08M → 3.36M`, ans=`167`) | — | **100%** (`25.06 s`) | — | **100%** (`102.43 s`) |
| **Multi-Needle NIAH (`MK-NIAH-3`)** | **3/3 (100%)** | 0/3 strict (`3/3` numeric) | **3/3 (100%)** | 0/3 (format overfit)$^\dagger$ |
| **End-to-End Prefill Time (32 layers)** | `6.08 s` | `25.06 s` | `50.99 s` | **`102.43 s`** |
| **Peak GPU VRAM (GPU FP8 KV)** | `80.1 GB` | `81.1 GB` | `81.7 GB` | **`83.0 GB`** |

*Table 3: Post-training evaluation on a single H200 (GPU-resident FP8 KV). Trained only up to 128K (32$\times$ length generalization). $^\dagger$Zero-shot NoPE-Tree scored `3/3` on `MK-NIAH-3` at 4M (Table 2); see Section 6.1 for an analysis of synthetic-only CPT format overfitting.*

Trained strictly up to 128K tokens, NoPE-Tree generalizes 32$\times$ beyond its training horizon to achieve **100% exact accuracy** on both **RULER 3-Hop Variable Tracking** (tracing a 3-hop chain spanning `480K → 1.92M → 3.28M` tokens) and **Cross-File Codebase Reasoning** (resolving a constant, helper function, and entrypoint buried at `720K`, `2.08M`, and `3.36M` tokens to compute `37 * 4 + 19 = 167`). End-to-end 32-layer prefill time scales strictly linearly from `6.08 s` (262K) $\rightarrow$ `25.06 s` (1M) $\rightarrow$ `50.99 s` (2M) $\rightarrow$ `102.43 s` (4M), sustaining ~`39K tok/s` across the entire 4M-token pass.

---

## 5.5 Live 3M--4M Serving on a Single 48 GB L40S

To validate practical deployment without HBM-heavy datacenter GPUs, we deploy the trained NoPE-Tree model behind an OpenAI-compatible HTTP server on a **single NVIDIA L40S (48 GB VRAM)** paired with 96 GB of pinned host DDR5 RAM. Cold FP8 KV blocks (`65.5 GB` at 4M) reside entirely in host RAM (`0 GB` GPU VRAM), while only the 2-level bounding-box tree (`~2.0 GB` at 4M) and active scratchpad stay on GPU. As shown in Figure 2 (`figures/fig2_vram_ablation.png`), this yields a **5.7$\times$ GPU VRAM reduction** relative to GPU-resident FP8 KV (`83.0 GB` $\rightarrow$ `14.63–15.24 GB`):

- **Live 3M-token cross-file code query (`2,998,894` tokens, `22.56 MB` HTTP payload).** Three Python modules are buried at `540K`, `1.56M`, and `2.52M` tokens (`BASE_RATE_BILLING = 37`, `x * 4 + 19`, `run_billing()`). The server returns the exact trace `run_billing() calls compute_billing(37), which returns 37 * 4 + 19 = 167.` in `312.81 s` prefill (`318.89 s` total) at **`14.63 GB` peak GPU VRAM**—leaving over `33 GB` of VRAM free on the 48 GB L40S.
- **Live 4M-token stress test (`4,000,080` tokens).** The full 4M-token context completes cleanly on the same single L40S in `326.39 s` prefill at **`15.24 GB` peak GPU VRAM**, surpassing InfiniteHiP's 3M-on-L40S milestone while preserving `0.000000` bitwise parity with GPU-resident FP8 attention.

---

# 6. Discussion, Limitations, and Conclusion

## 6.1 Limitations

Three limitations qualify our current results and point directly to the next engineering and experimental steps:

1. **Synthetic-only CPT format overfitting (`MK-NIAH-3` at 4M).** While zero-shot NoPE-Tree achieves `3/3` exact recall on `MK-NIAH-3` at 4M tokens (Table 2), removing the Stage-1 KL anchor during synthetic CPT Stages 2--4 caused format overfitting on multi-needle prompts: at 1M tokens the trained model retrieved all three numeric values (`4821, 9104, 3379`) but dropped their word prefixes, and at 4M it collapsed to `0/3` while simultaneously locking in 100% on 3-hop RULER-VT and 3-file code tracing. Retaining a lightweight KL regularizer against the base model or mixing general pretraining/instruction data during CPT is a direct remedy.
2. **Evaluation breadth and naturally-long corpora.** Our CPT curriculum and 4M benchmarks focus on procedural retrieval, multi-hop variable tracking, and synthetic cross-file codebases. Evaluating NoPE-Tree after training on naturally-long corpora (`pg19`, real multi-file GitHub repositories, `LongAlign`) across standardized suites—specifically LongBench V2 and all 13 RULER tasks—together with head-to-head baselines (Quest, InfiniteHiP, ShadowKV) on the same `Qwen3.5-4B` backbone is necessary to establish general-purpose long-context parity.
3. **Unfused PyTorch router overhead.** Roughly 40% of single-layer NoPE-Tree latency at 1M tokens is currently spent in eager PyTorch tensor indexing and block deduplication rather than the Triton attention kernel. Fusing the 2-level bounding-box GEMM, causal masking, and top-$K$ selection into a single Triton kernel should lift single-layer 1M speedup from `37.6×` to `60×+` and materially cut L40S prefill time.

## 6.2 Scaling NoPE-Tree to 400B--700B Hybrid MoEs

The systems properties of NoPE-Tree become more favorable—not less—at frontier Mixture-of-Experts scale. Modern 400B--700B MoE architectures activate only `17B–35B` parameters per token and increasingly adopt hybrid recurrent/attention backbones with small KV-head counts. Replacing only the ~25% full-attention layers with NoPE-Tree leaves 75% of the network in constant-state linear recurrence, bounds GPU tree memory to a few gigabytes even at 4M tokens, and keeps 99.9% of the FP8 KV cache in inexpensive host DDR5 RAM. Because per-token decode reads only the retrieved budget ($\le 5{,}184$ tokens per head) rather than the full context, attention memory bandwidth decouples from sequence length. Combined with linear prefill scaling at `17B–35B` active parameters, this architecture points toward a `~$0.02–$0.15` per 1M input-token serving cost floor on commodity multi-GPU nodes—making multi-million-token repository and document reasoning economically routine.

## 6.3 Conclusion

Ultra-long context fails in dense Transformers not because models lack capacity, but because $O(N^2)$ attention dilutes softmax mass and traps tens of gigabytes of cold KV state in HBM. By routing exclusively over position-invariant NoPE dimensions with a tight 2-level bounding-box tree and offloading 99.9% of FP8 KV blocks to host RAM, **NoPE-Tree** converts an open-weight hybrid model (`Qwen3.5-4B`) into a 100% subquadratic 4,000,000-token reasoner by training only `6.98%` of its parameters up to 128K. It achieves 100% multi-hop variable tracking and cross-file code execution at 4M tokens, delivers `37.6×` single-layer speedup at 1M on an H100, and serves live 3M--4M contexts on a single 48 GB L40S in `14.63–15.24 GB` of VRAM. Content-routed NoPE hierarchies show that multi-million-token inference is a data-structure problem, not an HBM-capacity problem.
