# Position Blinds the Index: Four-Million-Token Sparse Attention on a Single 48 GB GPU

**NoPE-Tree** — Subquadratic 4M-token sparse attention for partial-RoPE hybrid language models, with fused Triton FP8 kernels and CPU-offloaded KV serving on a single 48 GB GPU.

**Author:** Haresh K (Forge, `haresh@forge.inc`)  
**Paper:** [`paper/paper.pdf`](paper/paper.pdf) ([LaTeX source](paper/paper.tex)) · **Explainer Video:** [`video/nope_tree_explainer.mp4`](video/nope_tree_explainer.mp4)

---

## Core Idea

For a fixed query in the indexed coordinates, a min/max box gives the bound

$$\max_{k \in b}\; q \cdot k \;\le\; q \cdot k^{\text{mid}}_b + |q| \cdot k^{\text{rad}}_b.$$

Multiplying the radius term by $\lambda < 1$ gives a ranking heuristic. For example, with a query of
1 and keys of −1 and 1, the true maximum is 1 while the damped score is $\lambda$. Bounding the NoPE
coordinates alone also leaves the rotated contribution to the full attention logit unconstrained.

At multi-million-token contexts, standard bounding-box trees collapse for two reasons:
1. **Position blinds the index:** Rotary position embeddings (RoPE) rotate key coordinates across $[-1, +1]$ over multi-block spans, inflating every bounding box toward $[-\max|k|, +\max|k|]$.
2. **Deep trees over-coarsen:** A 4-level tree at 4M tokens merges 262,144 tokens into a single root box.

**NoPE-Tree** restricts bounding-box indexing strictly to the **192-dimensional position-invariant NoPE subspace** of partial-RoPE heads in `Qwen/Qwen3.5-4B` (24 linear Gated DeltaNet layers + 8 full-attention layers), caps every internal node at **$\le 1{,}024$ tokens** (tight 2-level tree, `min_root_nodes=4096`), applies radius damping ($\lambda = 0.10$), and offloads 99.9% of the FP8 KV cache to pinned host DDR5 RAM while keeping only the `~2.0 GB` index on GPU.

### Causality in tiled prefill

The published Qwen runs use tile means and partially overlapping parent boxes. The token mask applies
after page selection. A later query or key can therefore change an earlier row's selected pages.
The aligned suffix check in the original paper missed these cases. The [regression tests](test_causal_routing.py)
reproduce both and check unaligned prefix invariance. For new causal experiments, enable
`HSSAConfig(strict_causal=True)`. This uses the first query of each tile and descends the complete
children of a boundary parent without scoring its full box. The default preserves the published method.
[New Qwen experiments](QWEN.md) measure the prefix-only router on the full model, including
the accuracy gap observed on 128K RULER and a final-query read that reduces it.

---

## New full-model results

On two synthetic 4M prompts with a BF16 cache, the [matched full-model experiment](QWEN.md)
averaged **35.42 seconds sparse vs 1,639.01 seconds dense** on three H200s. That is
**46.27× faster prefill and 44.55× faster through each 20-token answer** by the ratio of
summed times. Decoding alone was slower. With 130 shorter RULER examples across 13 tasks,
a longer full-history read scored **88.12% vs 96.92% dense**, at 2.14× the total speed.

In separate FP8 trials, [Qwen3.5-4B](QWEN.md) processed four million tokens through all 32 layers in **29.16 s on
three H200s**, 79.23 s on one H200 or 85.54 s on one H100. Each is the mean time to the
first prediction on two repeated-background prompts using a GPU-resident FP8 cache and
BF16 weights. All three codes were correct on both prompts. The three-GPU configuration
used 10.4% more GPU-seconds than the single H200 configuration. These warmed runs exclude
tokenization and network time. See the [matched controls and accuracy limits](QWEN.md).
The [Gemma 4 experiments](gemma4/README.md) use a separate 31B model and host memory.

## Historical results

### 1. Complete 2×2 Router Ablation at 4,000,000 Tokens (`Qwen3.5-4B`, Single H200, Zero-Shot)

| Router Config @ 4,000,000 Tokens | Max Tokens / Node | Prefill Time | Peak VRAM | Multi-Needle Recall (15%, 50%, 85%) |
| :--- | ---: | ---: | ---: | :---: |
| 4-level tree + Full RoPE+NoPE (`min_root_nodes=64`) | 262,144 | 105.99 s | 84.0 GB | 0 / 3 (0%) |
| 4-level tree + NoPE-only (`min_root_nodes=64`) | 262,144 | 110.30 s | 86.1 GB | 0 / 3 (0%) |
| 2-level tree + Full RoPE+NoPE (`min_root_nodes=4096`) | 1,024 | 206.88 s* | 84.1 GB | 0 / 3 (0%) |
| **2-level tree + NoPE-only (`min_root_nodes=4096`, Ours)** | **1,024** | **104.09 s** | **83.0 GB** | **3 / 3 (100%)** |

*\*Cold-container first run including Triton JIT compilation; all other rows measured warm.*

### 2. Controlled 5-Way Official `NVIDIA/RULER` @ 128K (12 Tasks × 10 Samples, Matched Sparse Budgets)

The historical budget covers 5,184 tokens (one sink, 64 remote and 16 previous local blocks).
An aligned query can also see up to 64 tokens in its current block, for up to 5,248 total.

| Method @ 131,072 Tokens | 12-Task Avg | `qa_1` (SQuAD) | `qa_2` (HotpotQA) | `niah_multivalue` | Runtime | Speedup vs Dense |
| :--- | :---: | :---: | :---: | :---: | ---: | :---: |
| Dense (exact causal) | 78.22% | 80.0% | 50.0% | 77.5% | 1,433.2 s | 1.00× |
| **NoPE-Tree (flat NoPE, $\lambda=0.10$, Ours)** | **64.24%** | **50.0%** | **40.0%** | **57.5%** | **614.9 s** | **2.33×** |
| NoPE-Centroid (NoPE, $\lambda=0.0$) | 63.22% | 40.0% | 30.0% | 52.5% | 617.5 s | 2.32× |
| Quest-Full (RoPE+NoPE, $\lambda=1.0$) | 58.01% | 50.0% | 10.0% | 52.5% | 637.4 s | 2.25× |
| NoPE-Quest (NoPE only, $\lambda=1.0$) | 56.06% | 50.0% | 20.0% | 50.0% | 632.5 s | 2.27× |

### 3. Real-World Benchmarks & Single-L40S 3M–4M Serving

- **LongBench v2 (24-question subset, avg 39,855 tokens):** `10/24 (41.7%)` matching Dense (`10/24 = 41.7%`) at **2.96× faster** (`36.0 s` vs. `106.6 s`).
- **WikiText-103 Test Perplexity:** `6.739` vs. Dense `6.730` at 16K (`+0.13%`), `7.528` vs. Dense `7.480` at 32K (`+0.64%`).
- **Single-layer timing on an H100.** The historical 32-block benchmark used all 256 coordinates and skipped dense beyond 262K. Its 37.6× at 1M was projected. The [direct timing run](results/scaling_h100.json) uses a separate environment and measures both dense and strict NoPE at the same lengths.
- **Single 48 GB L40S Serving (CPU-Offloaded FP8 KV):** Live **2,998,894-token** cross-file code query answered exact (`167`) in **`14.63 GB` peak GPU VRAM**; **4,000,080-token** run completed in **`15.24 GB` peak GPU VRAM** (`0.000000` max diff vs. GPU-resident FP8 KV).

### 4. What the measurements establish

A new [single-layer benchmark](verify_scaling_modal.py) measures the prefix-only router on one H100 80 GB
with PyTorch 2.9.1+cu128 and Triton 3.5.1. It uses BF16 random tensors, 16 query heads, four KV heads,
head dimension 256, 64 retrieved pages, beam 64 and radius weight 0.10. Each time is the median of three
synchronized runs after warmup. The ratio uses the faster of the two dense medians. Expanding KV is untimed.

| Tokens | Dense native GQA (ms) | Dense expanded KV (ms) | Strict NoPE (ms) | Dense / sparse |
| ---: | ---: | ---: | ---: | ---: |
| 262,144 | 2,052.04 | 2,053.06 | 138.53 | 14.81× |
| 524,288 | 8,308.21 | 8,298.80 | 404.02 | 20.54× |
| 1,048,576 | 33,286.34 | 33,076.04 | 854.26 | 38.72× |

These are synthetic attention timings. Host transfers, model projections and generation are outside the
measurement. The original scaling plot below describes the historical configuration. The new dense path
is substantially slower at 262K, so mixing measurements across runs would distort the comparison.

[Re-scoring the saved answers](results/qwen_rescored.json) by key and value gives 3/3, 0/3, 1/3 and
0/3 at 262K, 1M, 2M and 4M for the trained checkpoint. The original scorer counted the two swapped
assignments at 2M as correct. The separate zero-shot 4M result used an explicit formatting instruction.
One question each for variable tracking and code tracing at 4M cannot establish general accuracy.
The [original results](results/eval_results.json) remain available. The saved training log covers the
last two stages. [The revised paper](paper/paper.pdf) describes these limitations.

<p align="center">
  <img src="paper/figures/fig1_scaling.png" width="48%" alt="Prefill Scaling H100"/>
  <img src="paper/figures/fig2_vram_ablation.png" width="48%" alt="4M Ablation and L40S VRAM"/>
</p>

---

### 5. Fused routing and grouped attention

The opt-in implementation reads only the candidate child boxes inside a Triton program. It avoids
writing a temporary copy for each tile. Packing two query heads from the same group reuses a KV read
while keeping separate causal positions and softmax accumulators. Both paths keep the 64-page
retrieval budget. Set the following options on HSSAConfig.

```python
from hssa_core import HSSAConfig

cfg = HSSAConfig(routing_mode="nope", top_k_blocks=64, beam_width=64,
                 radius_weight=0.10, strict_causal=True,
                 fused_children=True, heads_per_program=2)
```

One H100 per run, batch one, 1,048,576 synthetic BF16 tokens, 16 query heads, four KV heads, D=256.
Six alternating sparse trials follow compilation and warmup. Each run then times three warm dense SDPA
calls with expanded K/V. Reported ratios compare medians in the same run.

| Change | Reference strict (ms) | Optimized (ms) | Dense (ms) | Dense / optimized | Largest output change vs strict |
| --- | ---: | ---: | ---: | ---: | ---: |
| [Fused child scores](results/fused_children_h100.json) | 860.018 | 700.985 | 33,871.132 | 48.32× | 0 |
| [Fused scores and two heads per program](results/packed_h100.json) | 855.152 | 453.056 | 33,770.051 | 74.54× | 0.0004883 |

The second configuration was 1.89× faster than the strict sparse reference. All 131,072 head-tile
page lists matched that reference in each run. BF16 rounding can affect tied candidates on other
inputs. Peak allocated GPU memory was 21.63 GB for both sparse paths in the packed run.
The output differences are relative to the same sparse support. No dense output parity is implied.

[SubQ 1.1 Small Figure 12](https://subq.ai/docs/subq-1-1-small-model-card.pdf#page=16) reports an
isolated H100 layer against FlashAttention-2. [Savant](https://subq.ai/introducing-subq-savant)
reports time to first token of 45 seconds at 4M. Different geometry, kernels and systems prevent
a direct ranking. No speedup here should be applied to the whole model or to a 4M serving request.

```sh
python -m pytest -q test_causal_routing.py test_score_probes.py test_qwen_cache.py gemma4
python score_probes.py
modal run verify_scaling_modal.py::run
modal run verify_scaling_modal.py::compare --pack 1
modal run verify_scaling_modal.py::compare --pack 2
```

## Gemma 4 research

The [Gemma 4 31B adapter](gemma4/README.md) includes matched dense controls, host offload,
a partial-RoPE reconstruction kernel and an ablation on final-query routing. Its measurements
are separate from the Qwen paper.

## Quickstart (Modal)

```bash
pip install modal
modal setup
```

### 1. Run Unit Tests & 8K → 1M Single-Layer Scaling Benchmark (H100)
```bash
modal run bench_modal.py
```

### 2. Run 4,000,000-Token Multi-Needle Evaluation (H200)
```bash
modal run eval_4m_modal.py::strict_codes
```

### 3. Run Controlled 5-Way Official `NVIDIA/RULER` @ 128K (H200)
```bash
modal run eval_controlled_ablation_modal.py::run_controlled_128k
```

### 4. Run Staged Long-Context Uptraining (`KL 16K → 32K → 64K → 128K`, 6.98% Params)
```bash
modal run train_modal.py
```

### 5. Deploy OpenAI-Compatible 4M Server + Web Playground on 1× L40S (48 GB)
```bash
modal deploy serve_modal.py
```

### 6. Recompile the LaTeX Paper PDF on Modal
```bash
modal run paper/compile_modal.py
```

---

## Repository Structure

```text
.
├── hssa_core.py                        # 2-level NoPE bounding-box tree, Triton FP8 & staged kernels, checkpointed SDPA backward
├── qwen35_hssa.py                      # Drop-in Qwen3.5 surgery, GPU FP8 KV buffer, CPU-offloaded pinned FP8 KV buffer
├── bench_modal.py                      # Parity, zero-causal-leak test, H100 8K-1M scaling, 16K-128K NIAH
├── eval_1m_modal.py                    # 16K PPL + chunked-prefill 256K-1M evaluation
├── eval_4m_modal.py                    # 1M-4M FP8 KV & NoPE-routing evaluation on H200
├── ablate_4m_cell4_modal.py            # 2x2 factorial 4th cell (2-level + Full RoPE+NoPE @ 4M)
├── eval_realworld_modal.py             # WikiText-103 PPL + LongBench v2 + real-prose multi-seed evaluation
├── eval_official_ruler_modal.py        # Official NVIDIA/RULER 32K & 128K benchmark
├── eval_controlled_ablation_modal.py   # Controlled 5-way 128K RULER comparison (Dense, Quest, NoPE-Quest, NoPE-Tree, Centroid)
├── train_modal.py                      # 4-stage uptraining pipeline (KL 16K -> 32K -> 64K -> 128K)
├── serve_modal.py                      # OpenAI-compatible 4M API + Web Playground on single 48 GB L40S
├── diag_cpu_kv.py                      # Bitwise parity verifier (0.000000 max diff) for CPU-offloaded FP8 KV
├── results/                            # Raw JSON metrics (train_metrics, eval_results, realworld_final, official_ruler, controlled_ruler_128k)
├── paper/                              # LaTeX source (paper.tex, references.bib), compiled paper.pdf, and figure generator
├── video/                              # 3Blue1Brown-style Manim explainer script & rendered 1080p MP4
└── PAPER_LOG.md                        # Complete chronological experiment & engineering log
```

---

## Citation

```bibtex
@article{haresh2026nopetree,
  author  = {Haresh K},
  title   = {Position Blinds the Index: Four-Million-Token Sparse Attention on a Single 48~{GB} {GPU}},
  journal = {Forge Technical Report},
  year    = {2026}
}
```

## License

MIT License — see [`LICENSE`](LICENSE).
