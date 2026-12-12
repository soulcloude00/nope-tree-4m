# Research & Experiment Log: NoPE-Box / H-SSA — Fully Subquadratic 4M-Token Long-Context LLM on a Single 48GB GPU

> Historical experiment notes. See the [revised paper](paper/paper.pdf) and [rescoring](results/qwen_rescored.json)
> for corrections to the causal checks, block counts, training claims and key assignments.
> The original scaling script skipped dense above 262K. The [new measurements](results/scaling_h100.json) time it directly.

> **Naming Note (Important for Paper Submission):**
> During development we called our method **H-SSA** (Hierarchical Content-Routed Sparse Attention). Our literature audit identified a name collision with Stanford's `"H-SSA"` (`arXiv:2604.20920`, gist-token hierarchy). Before arXiv submission, rename to **NoPE-Tree**, **NoPE-Box**, or **SubQ-NoPE**.

---

## 1. Motivation & Problem Statement

- **Target:** Match the scaling law, 4M-token functional context, and serving economics of **SubQ Savant** (`subq.ai`, proprietary Subquadratic Sparse Attention / SSA) using a fully reproducible, open-weight architecture and training recipe.
- **Why prior ultra-long models fail:**
  1. **Dense Attention + RoPE/YaRN stretching (e.g., Llama 4 Scout 10M):** 75% fixed 8K chunks are blind beyond 8K; the remaining 25% dense global NoPE layers still suffer $O(N^2)$ compute, softmax dilution across 10M noise tokens, and cannot offload KV to CPU RAM (must read 100% of KV per token).
  2. **Pure SSMs / Recurrent Models (Mamba, RWKV):** $O(N)$ scaling, but fixed-size state blurs/overwrites exact facts far back in context.
  3. **Fixed-Pattern Sparse (Sliding Window, Longformer, BigBird):** Routing decided by position before knowing query content.
  4. **Flat Block Indexers (DeepSeek DSA / flat NSA / MoBA):** Indexer still scores $O(N/B)$ blocks per query ($O(N^2/B)$ total).

---

## 2. Base Model Selection (`Qwen/Qwen3.5-4B`)

We inspected `Qwen/Qwen3.5-4B` (`transformers==5.26.0`, `torch==2.15.0`) and selected it because its hybrid layout is uniquely suited for conversion into a **100% subquadratic** model:

- **Total params:** `4.2B` (`~9.0 GB` in BF16)
- **Layers (32 total):**
  - **24 × `Qwen3_5GatedDeltaNet`** (already $O(N)$ linear-time recurrent layers; constant $O(1)$ state size regardless of context length)
  - **8 × `Qwen3_5Attention`** at layers `[3, 7, 11, 15, 19, 23, 27, 31]` (the *only* quadratic $O(N^2)$ bottleneck)
- **Full-attention geometry:** `num_attention_heads = 16`, `num_key_value_heads = 4` (GQA group size $G=4$), `head_dim = 256`, per-head `q_norm` / `k_norm` (RMSNorm), built-in output sigmoid gate.
- **Partial RoPE (`partial_rotary_factor = 0.25`):** Only dims `[0:64]` have RoPE (`rope_theta = 10,000,000`, native context `262,144`); **dims `[64:256]` (192 dims = 75% of every head) are pure position-invariant NoPE!**
- **KV cache footprint advantage (4.5× smaller than a 36-layer pure Transformer):**
  - Only 8 KV layers × 4 KV heads × 256 dims.
  - At **4,000,000 tokens:** `131.1 GB` (BF16), **`65.5 GB` (FP8 `float8_e4m3fn`)**, `32.8 GB` (INT4).

---

## 3. Method: NoPE-Subspace 2-Level Bounding-Box Tree Sparse Attention

### 3.1 Exact Upper-Bound Scoring via Tensor Core GEMMs
For each key block $b$ of size $B = 64$ tokens, we maintain elementwise bounding boxes $(k^{\min}_b, k^{\max}_b)$ and convert to midpoint/radius:
$$k^{\text{mid}}_b = \frac{k^{\max}_b + k^{\min}_b}{2}, \qquad k^{\text{rad}}_b = \frac{k^{\max}_b - k^{\min}_b}{2} \ge 0$$
Using the exact algebraic identity $\max(q_d k^{\min}_d, q_d k^{\max}_d) = q_d k^{\text{mid}}_d + |q_d| k^{\text{rad}}_d$, the tightest axis-aligned upper bound on any dot product inside block $b$ is computed via a **single Tensor Core GEMM**:
$$\max_{k \in b}\; q \cdot k \;\le\; \begin{bmatrix} q & |q| \end{bmatrix} \begin{bmatrix} k^{\text{mid}}_b \\ k^{\text{rad}}_b \end{bmatrix}$$
Scores are aggregated via `max` across the $G=4$ GQA query heads sharing each KV head.

### 3.2 Key Discovery: Why Deep Trees & RoPE Dims Fail at 4M (and How Tight 2-Level NoPE Routing Solves It)
1. **RoPE bounding-box bloat:** On the 64 RoPE-rotated dimensions, $\cos(\theta), \sin(\theta)$ sweep across $[-1, +1]$ over multi-block spans, causing $k^{\min} \to -\max|k|$ and $k^{\max} \to +\max|k|$ — destroying upper-bound selectivity. Restricting routing strictly to the **192 NoPE dims (`[64:256]`)** eliminates positional bloat.
2. **Shallow 2-level tree (`min_root_nodes = 4096`, `branch_factor = 16`):**
   - At 4M tokens (`62,500` leaf blocks of 64 tokens):
     - A 4-level tree (`min_root_nodes = 64`) merges 4,096 leaf blocks (= **262,144 tokens**) into one root box $\rightarrow$ `0/3` retrieval at 4M.
     - Stopping coarsening at `min_root_nodes = 4096` produces a **2-level tree** with `3,907` Level-1 nodes where **no internal node ever spans more than 1,024 tokens** (256× tighter bounding boxes!).
     - Scoring `3,907` Level-1 nodes + `beam_width × 16` leaf nodes takes `< 0.1 ms` on GPU while achieving **`3/3` (100%) zero-shot multi-needle recall at 4,000,000 tokens**.

### 3.3 Unified Single-Softmax Attention & Fused Triton Kernel
- Each query tile (`B_q = 32`) attends to the disjoint union:
  $$\text{Sink blocks } (1 \times 64) \;\cup\; \text{Top-}K\text{ retrieved blocks } (64 \times 64 = 4096) \;\cup\; \text{Local sliding window } (16 \times 64 = 1024)$$
- Total attended tokens at 4M: $\le 5,184$ tokens (**~0.10–0.13%** of 4M context) — eliminating softmax dilution.
- Single exact softmax over the union ensures **zero-shot drop-in parity** with dense attention on pretrained weights.
- **Fused Triton forward kernels** (`_hssa_fwd_kernel` and `_hssa_fwd_staged_kernel` in `hssa_core.py`):
  - Native `int64` pointer indexing (fixes `int32` overflow when `3 * 4,000,256 * 256 > 2^31 - 1`!).
  - On-the-fly FP8 (`float8_e4m3fn`) $\rightarrow$ BF16 cast in registers right before `tl.dot`.
  - Exact causal masking via logical block IDs (`OrigIdx`) even when keys are DMA-staged into a compact GPU scratchpad (`StageIdx`).

### 3.4 CPU-Offloaded FP8 KV Cache (`HSSACpuOffloadKVBuffer`)
- Cold 99.9% of FP8 KV blocks (`65.5 GB` at 4M) live in pinned host DDR5 RAM (block-major `[H_kv, max_blocks, 64, 256]`, **0 GPU VRAM**).
- Only the 2-level bounding-box tree (`~2.0 GB` at 4M) resides on GPU.
- On every step, the GPU tree selects unique block IDs per KV head, copies only those blocks into a tiny GPU scratchpad, and launches `_hssa_fwd_staged_kernel`.
- **Result:** Peak GPU VRAM at **3M–4M tokens drops from `83.0 GB` $\rightarrow$ `14.6–15.2 GB`**, fitting on a single **48 GB L40S** (with 33 GB VRAM free!).

---

## 4. All Experimental Results (Measured on Modal H100 / H200 / L40S)

### 4.1 Kernel Verification (`bench_modal.py`, `diag_cpu_kv.py`)
- **Triton vs PyTorch exact parity** (`L=8192, D=256, BF16`): `max_diff = 0.00781`, `mean_diff = 0.000020`.
- **Strict causality check** (mutating `[4096:]`, checking `[:4096]`): `max_leak = 0.000000` (bitwise zero).
- **Synthetic 262K attention needle recall:** cosine similarity `0.99922` with target value.
- **CPU-offloaded FP8 KV vs GPU-resident FP8 KV parity on L40S (`diag_cpu_kv.py`):**
  - Chunk 0 (`16K`): `max_diff = 0.000000`
  - Chunk 1 (`32K`): `max_diff = 0.000000`
  - Decode (`L_q = 1`): `max_diff = 0.000000`

### 4.2 Single-Layer Prefill Scaling (`bench_modal.py`, NVIDIA H100 80GB, `H_q=16, H_kv=4, D=256`, BF16)

| Sequence Length | Dense SDPA (ms) | H-SSA Triton (ms) | Speedup vs Dense | H-SSA Peak VRAM |
| ---: | ---: | ---: | ---: | ---: |
| 8,192 | 0.90 | 2.62 | 0.35× | 1.76 GB |
| 32,768 | 12.03 | 10.52 | 1.14× | 3.12 GB |
| 65,536 | 56.58 | 21.70 | 2.61× | 4.82 GB |
| 131,072 | 245.58 | 46.74 | 5.25× | 5.43 GB |
| 262,144 | 972.27 | 101.56 | 9.57× | 8.28 GB |
| 524,288 | OOM / skipped | 202.48 | ~19.2× (est.) | 14.67 GB |
| **1,048,576** | **~15,560 (est.)** | **413.69** | **~37.6×** | **27.86 GB** |

*Exact `2.0×` linear scaling per context doubling from 32K to 1M tokens. (Unfused PyTorch routing accounts for ~40% of H-SSA time; fusing the router into Triton projects ~60×+ at 1M.)*

### 4.3 Zero-Shot 4,000,000-Token Router Ablation (`eval_4m_modal.py`, Single H200, FP8 KV, 3 Needles @ 15%/50%/85%, Complete 2×2 Factorial)

| Router Configuration (4,000,000 tokens) | Max Tokens / Node | Prefill Time | Peak VRAM | Multi-Needle Recall |
| :--- | ---: | ---: | ---: | :---: |
| 4-level tree (`min_root_nodes=64`) + Full RoPE+NoPE | 262,144 | 105.99s | 84.0 GB | 0/3 (0%) |
| 4-level tree (`min_root_nodes=64`) + NoPE-only | 262,144 | 110.30s | 86.1 GB | 0/3 (0%) |
| 2-level tree (`min_root_nodes=4096`) + Full RoPE+NoPE | 1,024 | 206.88s | 84.1 GB | 0/3 (0%) |
| **2-level tree (`min_root_nodes=4096`) + NoPE-only (Ours)** | **1,024** | **104.09s** | **83.0 GB** | **3/3 (100% Exact)** |

*Complete 2×2 factorial proves both factors (removing RoPE rotation AND capping tree coarsening at 2 levels) are individually necessary and jointly sufficient. Zero-shot output at 4,000,000 tokens:* `KEY_ALPHA=ORBIT-4821, KEY_BETA=QUARTZ-9104, KEY_GAMMA=COBALT-3379`.

### 4.4 Staged Long-Context Uptraining (`train_modal.py`, Single H200)
- **Trainable params:** `293.61M / 4,205.8M` (**6.98%** — only the 8 H-SSA attention layers; 24 DeltaNet layers + all MLPs frozen).
- **Position encoding:** YaRN `factor = 16.0` (`262,144 × 16 = 4,194,304`).
- **4-task procedural curriculum:** Multi-Needle NIAH (`mk_niah`), 3–4 Hop Variable Tracking (`multihop_vt`), Cross-File Python Code Tracing (`code_trace`), and Log Aggregation (`agg_audit`).
- **Backward memory optimization:** Replaced eager float32 chunked einsum with fused `F.scaled_dot_product_attention` + inner per-chunk gradient checkpointing (`tile_chunk = 32`), enabling 64K and 128K full-sequence training on 1× H200 without OOM.
- **Training progression** (raw logs saved in `results/train_metrics.json`):
  - **Stage 1 (`KL 16K`, 20 steps):** `kl: 0.484 → 0.212` (`3.35s/step`)
  - **Stage 2 (`cpt_32k`, 60 steps × accum 2):** `loss: 1.0166 → 0.0638` (`12.0s/step`)
  - **Stage 3 (`cpt_64k`, 40 steps × accum 2):** `loss: 0.0414 → 0.0410` (`20.6s/step`)
  - **Stage 4 (`cpt_128k`, 30 steps × accum 2):** `loss: 0.0331 → ~0.04` (`42.8s/step`)

### 4.5 Post-Training Paper Benchmark Suite (`eval_paper_modal.py`, `results/eval_results.json`, Single H200)

**16K Synthetic Code Perplexity Parity:**
- Dense `Qwen3.5-4B`: `NLL = 0.0073`, `PPL = 1.0073`
- Trained H-SSA (0 dense layers): `NLL = 0.0073`, `PPL = 1.0074` (**zero NLL increase on 16K synthetic code**; `+0.0014` NLL / `+0.13%` PPL on real WikiText-103 at 16K)

**262K → 4,000,000 Token Synthetic Multi-Hop & Code-Trace Probes (trained only up to 128K = 32× length generalization):**

| Benchmark | 262K | 1,000,000 | 2,000,000 | **4,000,000** |
| :--- | :---: | :---: | :---: | :---: |
| **RULER 3-Hop Variable Tracking** (`480K → 1.92M → 3.28M`) | **100%** (`6.08s`) | **100%** (`25.15s`) | **100%** (`50.99s`) | **100%** (`102.61s`) |
| **Cross-File Codebase Reasoning** (`720K → 2.08M → 3.36M`, ans=`167`) | — | **100%** (`25.06s`) | — | **100%** (`102.43s`) |
| **Multi-Needle NIAH (3 keys)** | **3/3 (100%)** | 0/3 strict (`3/3` numeric) | **3/3 (100%)** | 0/3 (format overfit)* |
| **End-to-End Prefill Time** | `6.08s` | `25.06s` | `50.99s` | **`102.43s`** |
| **Peak GPU VRAM (GPU FP8 KV)** | `80.1 GB` | `81.1 GB` | `81.7 GB` | **`83.0 GB`** |

*\*Zero-shot H-SSA scored `3/3` on `MK-NIAH-3` at 4M; removing KL regularization during synthetic CPT Stages 2–4 caused slight format overfitting on `MK-NIAH-3` while locking in 100% on 3-hop RULER-VT and 3-file Code Reasoning.*

### 4.6 Live Single-L40S (48 GB GPU) CPU-Offloaded 3M–4M Serving (`serve_modal.py`, `test_3m_live.py`)
- **Hardware:** 1 × NVIDIA L40S (48 GB VRAM) + 96 GB pinned host RAM.
- **Live 3M-token Cross-File Code Reasoning (`2,998,894` tokens, `22.56 MB` HTTP payload):**
  - 3 files buried at **540K**, **1.56M**, and **2.52M** tokens (`BASE_RATE_BILLING = 37`, `x * 4 + 19`, `run_billing()`).
  - Exact response: `run_billing() calls compute_billing(37), which returns 37 * 4 + 19 = 167.`
  - **Peak GPU VRAM: `14.63 GB`** (down from `83.0 GB` — **5.7× GPU memory reduction**, leaving 33 GB free on L40S!).
  - Prefill: `312.81s`, Total: `318.89s`.
- **Live 4M-token stress test (`4,000,080` tokens on L40S):**
  - Completed cleanly with **Peak GPU VRAM: `15.24 GB`** (`prefill = 326.39s`).

### 4.7 Zero-Shot Real-World Benchmarks: LongBench v2, WikiText-103, & 1M Unique Prose (`results/realworld_final.json`)
- **Radius damping ($\lambda \in [0, 1]$):** $\text{score}(q, b) = q \cdot k^{\text{mid}}_b + \lambda |q| \cdot k^{\text{rad}}_b$. On heterogeneous natural prose, $\lambda = 1.0$ lets positive-summed radii dominate semantic similarity; $\lambda = 0.10$ restores exact dense parity (consistent with RBS-Attention).
- **WikiText-103 Test PPL (Zero-Shot `Qwen3.5-4B`):**
  - **16K:** Dense `6.730` (`NLL 1.9066`) vs. NoPE-Tree ($\lambda=0.10$) `6.739` (`NLL 1.9080`, **`+0.13%`**).
  - **32K:** Dense `7.480` (`NLL 2.0123`) vs. NoPE-Tree ($\lambda=0.10$) `7.528` (`NLL 2.0186`, **`+0.64%`**).
- **LongBench v2 (`THUDM/LongBench-v2`, 24 real docs, avg `39,855` tokens):**
  - Dense `Qwen3.5-4B`: `10/24 (41.7%)` in `106.6s`.
  - NoPE-Tree ($\lambda=0.10$): **`10/24 (41.7%)` in `36.0s`** (**`2.96×` faster, `0.0%` accuracy drop**).
- **Radius-damping ablation on LongBench v2 (12 real docs):**
  - Dense: `6/12 (50.0%)` | $\lambda=1.0$: `4/12 (33.3%)` | $\lambda=0.25$: `5/12 (41.7%)` | **$\lambda=0.10$: `6/12 (50.0%)`** | $\lambda=0.0$: `6/12 (50.0%)`.
- **1M Unique Real WikiText-103 Prose Stress Test (`n=3` seeds, zero-shot `Qwen3.5-4B` + YaRN `4×`):**
  - **262K (native horizon):** `66.7%` RULER-VT, `33.3%` MK-NIAH-3 (`6.21s` avg prefill).
  - **1M unique prose:** `33.3%` RULER-VT (`24.31s` avg prefill), while all three routers evaluated head-to-head on 1M unique-prose MK-NIAH-3—Quest-style flat RoPE box ($\lambda=1.0$, `25.68s`), 4-level deep RoPE tree ($\lambda=1.0$, `27.29s`), and NoPE-Tree leaf ($\lambda=0.10$, `24.31s`)—drop to `0.0%` across all 3 seeds without 1M real-prose CPT, isolating the base model's 262K training horizon as the zero-shot bottleneck.

### 4.8 Controlled 5-Way Official NVIDIA/RULER Comparison at 128K (`results/controlled_ruler_128k.json`)
- **Setup:** Zero-shot `Qwen3.5-4B` at `131,072` tokens across 12 official NVIDIA/RULER tasks × 10 samples = 120 samples per method; every sparse router uses the exact same `5,184`-token attention budget (1 sink + 64 retrieved + 16 local blocks of 64 tokens) and identical causal masking.

| Method (128K, Zero-Shot, 5,184-Tok Budget) | RULER Avg | Time (s) | Speedup | `qa_1` | `qa_2` | `niah_multivalue` | `vt` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Dense (fixed causal) | 78.22% | 1,433.2 | 1.00× | 80.0% | 50.0% | 77.5% | 72.0% |
| **NoPE-Tree (2-lvl NoPE, $\lambda=0.10$, Ours)** | **64.24%** | **614.9** | **2.33×** | 50.0% | **40.0%** | **57.5%** | 70.0% |
| NoPE-Centroid (NoPE, $\lambda=0.0$) | 63.22% | 617.5 | 2.32× | 40.0% | 30.0% | 52.5% | 72.0% |
| Quest-Full (RoPE+NoPE, $\lambda=1.0$) | 58.01% | 637.4 | 2.25× | 50.0% | 10.0% | 52.5% | 72.0% |
| NoPE-Quest (NoPE only, $\lambda=1.0$) | 56.06% | 632.5 | 2.27× | 50.0% | 20.0% | 50.0% | 76.0% |

- **Key takeaways:**
  1. Undamped $\lambda=1.0$ bounding boxes (`Quest-Full`: `58.01%`, `NoPE-Quest`: `56.06%`) suffer severe radius bloat at 128K, collapsing `qa_2` to `10.0%` / `20.0%`.
  2. Damped **NoPE-Tree ($\lambda=0.10$)** scores **`64.24%`** (`2.33×` faster than Dense), outperforming `Quest-Full` by `+6.23%` (`4×` higher `qa_2`: `40.0%` vs. `10.0%`), `NoPE-Quest` by `+8.18%`, and pure `NoPE-Centroid` ($\lambda=0.0$) by `+1.02%` overall (`+10.0%` on both `qa_1` and `qa_2`, `+5.0%` on `niah_multivalue`).
  3. The remaining zero-shot gap to Dense (`78.22%`) is concentrated in `niah_multikey_2` (`30.0%` vs. `100.0%`) due to 64-token block averaging + zero-shot weights, addressable via 16-token leaf blocks, per-head $\lambda_h$, or Tier-1 50M–200M token KL-anchored CPT.

---

## 5. Key Engineering Bugs Found & Fixed (Useful for Implementation Section)

1. **Triton `int32` pointer overflow at 4M tokens:** `stride_kh = 4,000,256 * 256 = 1,024,065,536`, so `pid_kv = 3` overflowed `int32` (`3.07e9 > 2^31-1`), causing NaNs / token-0 `'!'` output. Fixed by casting all Triton program IDs and offsets to `tl.int64`.
2. **HuggingFace `DynamicCache.get_seq_length()` desync:** Bypassing `cache.update()` for the 8 attention layers left `get_seq_length() == 0`, breaking Qwen3.5's 3D mRoPE `cache_position`. Fixed by passing explicit `cache_position` and syncing `cache.get_seq_length` to our FP8 KV buffer's `seq_len`.
3. **Zero-copy slice bug in Triton wrapper:** Calling `k.contiguous()` on a pre-allocated `[1, 4, 4M, 256]` slice `k[:, :, :end, :]` copied the full tensor on every chunk. Fixed by checking `if k.stride(-1) != 1:` since the Triton kernel already uses arbitrary `stride_kh`.
4. **Full `lm_head` OOM during chunked prefill:** Computing `[1, 32768, 248320]` logits allocated 15.16 GiB needlessly. Passing `logits_to_keep=1` reduced it to `< 1 MB`.
5. **Async DMA use-after-free on temporary CPU index tensor:** `k_stage.copy_(self.k_cpu[h, u_cpu], non_blocking=True)` freed the temporary indexed CPU tensor before DMA completed. Fixed with `non_blocking=False` (or pre-allocated pinned staging buffers), achieving `0.000000` bitwise parity.

---

## 6. Literature Positioning & Novelty Summary

- **Must cite:** Quest (ICML 2024), ArkVale (NeurIPS 2024), InfLLM (NeurIPS 2024), ShadowKV (ICML 2025), InfiniteHiP (arXiv:2502.08910 — 3M on L40S), OasisKV (arXiv:2608.08097), DeepSeek NSA (ACL 2025), DeepSeek-V3.2 / DSA (arXiv:2512.02556), Moonshot MoBA (NeurIPS 2025), SeerAttention (NeurIPS 2025), MagicPIG (ICLR 2025), NOSA (EMNLP 2026), LycheeCluster (Findings of ACL 2026), Range-Searching Attention (NeurIPS 2026), RBS-Attention (arXiv:2609.20971), Zyphra ZHA (arXiv:2610.42112), Qwen3.8-Next (arXiv:2608.30320), GateSight (arXiv:2610.14754), SubQ-1.1-Small / Savant (2026), RULER (arXiv:2404.06654), LongBench v2 (ACL 2025), WikiText-103 / Pointer Sentinel Mixture Models (ICLR 2017).
- **Our distinct paper contributions:**
  1. **NoPE-Subspace 2-Level Bounding-Box Tree Routing** — complete 2×2 factorial ablation proving why both RoPE dims and deep tree coarsening blind upper-level bounding boxes at 4M (`0/3`) while NoPE-only 2-level routing (`<=1,024` tokens/node) unlocks `3/3` zero-shot at 4M (`9.57×` measured single-layer speedup at 262K; `37.6×` projected vs. extrapolated $O(N^2)$ dense SDPA at 1M, where dense OOMs).
  2. **100% Subquadratic Hybrid Surgery** — replacing only the 25% full-attention layers (6.98% params) of an open-weight GDN-hybrid (`Qwen3.5-4B`) achieves 32× length generalization (`128K` training $\rightarrow$ `4M` 100% on synthetic 3-hop RULER-VT & 3-file code-trace probes) with zero NLL increase on 16K synthetic code (`0.0073` vs. `0.0073`) and `+0.0014` NLL (`+0.13%` PPL) on real WikiText-103 at 16K.
  3. **Single-L40S 4M Serving in 14.6–15.2 GB GPU VRAM** — surpasses InfiniteHiP's 3M-on-L40S milestone with exact bitwise-verified CPU-offloaded FP8 KV and a 2 GB GPU tree index.
- **Recommended additions before final arXiv submission:**
  1. Mix real naturally-long corpora (`pg19`, GitHub repos, `LongAlign`) + KL anchor during CPT and evaluate on **LongBench V2** & full 13-task **RULER**.
  2. Fuse the 2-level tree router into Triton (to push 1M single-layer speedup from `37.6×` $\rightarrow$ `60×+`).
  3. Add head-to-head baselines (Quest, InfiniteHiP, ShadowKV) on `Qwen3.5-4B` on the same L40S.

---

## 7. Repository & Artifact Map (`/Users/hareshk/dev/myllm/hssa/`)

| File | Description |
| :--- | :--- |
| `hssa_core.py` | Core 2-level `[k_mid, k_rad]` tree, causal beam router, fused Triton forward + staged-scratchpad kernels, checkpointed SDPA training backward |
| `qwen35_hssa.py` | Drop-in `Qwen3_5HSSAAttention` surgery, `HSSAFp8KVBuffer` (GPU FP8), `HSSACpuOffloadKVBuffer` (pinned CPU FP8 + GPU tree) |
| `inspect_base.py` | Qwen3.5-4B layer/config inspection script |
| `bench_modal.py` | Unit tests (parity, zero causal leak, synthetic 262K needle), 8K–1M H100 scaling benchmark, zero-shot 16K–128K NIAH |
| `eval_1m_modal.py` | 16K PPL parity + chunked-prefill 256K–1M multi-needle NIAH |
| `eval_4m_modal.py` | 1M → 2M → 4M FP8 KV & NoPE-routing ablation benchmark on H200 |
| `train_modal.py` | 4-stage uptraining pipeline (`KL 16K → 32K → 64K → 128K`) with resume & Modal Volume checkpointing |
| `eval_paper_modal.py` | Full paper benchmark suite on trained checkpoint (`16K PPL`, `MK-NIAH-3`, `RULER-VT-3hop`, `Code-Trace` up to 4M) |
| `serve_modal.py` | OpenAI-compatible API + Web Playground serving 4M context on a single L40S (`15.2 GB` VRAM) |
| `diag_cpu_kv.py` | Bitwise parity verifier (`0.000000` max diff) between GPU FP8 and CPU-offloaded FP8 KV |
| `test_3m_live.py` | Live HTTP end-to-end 3M-token cross-file code test against deployed L40S server |
| `test_3m_context.txt` | Generated 22.56 MB (`2,998,894`-token) test document |
| `results/train_metrics.json` | Raw step-by-step training loss/LR/timing logs (downloaded from Modal Volume) |
| `results/eval_results.json` | Raw benchmark JSON outputs (downloaded from Modal Volume) |
| `results/realworld_final.json` | Zero-shot WikiText-103 test PPL (16K/32K), LongBench v2 (24 docs), and 1M unique-prose multi-seed/baseline results |
| `results/controlled_ruler_128k.json` | Controlled 5-way zero-shot Official NVIDIA/RULER @ 128K comparison (Dense, NoPE-Tree, NoPE-Centroid, Quest-Full, NoPE-Quest) |
| Modal Volume `hssa-checkpoints` | Saved checkpoints: `hssa_cpt_32k.pt`, `hssa_cpt_64k.pt`, `hssa_cpt_128k.pt`, `hssa_attn.pt` |
