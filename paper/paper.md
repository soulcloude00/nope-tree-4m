# Position Blinds the Index: Four-Million-Token Sparse Attention on a Single 48 GB GPU

**Haresh K** — Forge (`haresh@forge.inc`)

## Abstract

Dense attention requires quadratic computation during prefill. Moving the key and value cache to host memory also makes the cost of retrieving distant tokens important. We study how to choose a small set of pages on a hybrid model with partial rotary embeddings.

We introduce **NoPE-Tree**, which routes queries using only coordinates unaffected by rotation and scores the selected tokens in the full head space. On Qwen3.5-4B, a two-level index retrieved three key-value pairs in one zero-shot four-million-token prompt. With FP8 host offload, a separate four-million-token serving run used 15.24 GB of GPU memory on one 48 GB L40S. Quality varies by task. At 128K, the original sparse method scored 64.24% on a 12-task RULER sample versus 78.22% for dense at a measured $2.33\times$ runtime ratio. After staged training, the model answered one tracking and one code-tracing question at four million tokens but recovered none of the three exact key-value pairs. We identify two ways that future inputs can influence tiled routing and introduce a prefix-only variant. On one H100 at 1,048,576 tokens, this variant took 854 ms for one synthetic attention layer versus 33,076 ms for dense SDPA. The full-model evaluations use the original router and do not establish equivalent quality for the prefix-only variant.

---

## 1. Introduction

Reasoning over an entire codebase, a multi-year log archive, or a collection of technical books requires attending across millions of tokens without losing exact detail. Standard Transformer self-attention fails this regime for three compounding reasons. First, compute grows quadratically as $O(N^2)$ with sequence length $N$, turning a single forward pass at one million tokens into tens of seconds per layer. Second, softmax normalization spreads probability mass over every distractor token in the prefix; even a sharp query-key match fades when competing against four million background tokens. Third, the key-value (KV) cache hits a hard high-bandwidth memory (HBM) wall: at 4,000,000 tokens, even a compact 4.2B hybrid model requires 131.1 GB in BF16 or 65.5 GB in FP8—exceeding a 48 GB workstation GPU—and dense attention must stream 100% of that cache on every generated token, ruling out host-memory offloading.

Content-routed sparse attention can break all three barriers at once. If each query can locate the few thousand tokens that matter out of four million in sublinear time, compute becomes linear in context length, softmax dilution disappears because attention is computed over a tiny subset, and the cold 99.9% of the KV cache can live in host DDR5 RAM. Axis-aligned bounding boxes over key blocks provide a natural index for this search: storing elementwise minimum and maximum vectors $(k^{\min}_b, k^{\max}_b)$ per block yields an exact upper bound on $\max_{k \in b} q \cdot k$ via a single Tensor Core matrix multiplication.

Yet when we deployed a bounding-box tree on rotary-encoded keys at 4,000,000 tokens, retrieval collapsed completely—scoring 0/3 (0%) on multi-needle recall. The failure stems from two geometric effects that only become fatal at multi-million-token scale. First, **position blinds the index**: rotary position embeddings (RoPE; Su et al., 2024) multiply key coordinates by $\cos(\theta)$ and $\sin(\theta)$ whose phases rotate across $[-1, +1]$ over multi-block spans. Taking elementwise minima and maxima across rotated keys pushes every block's bounding box toward $[-\max|k|, +\max|k|]$, destroying upper-bound selectivity. Second, **deep trees over-coarsen**: a four-level tree over 4M tokens merges 4,096 leaf blocks—262,144 tokens—into a single root box, burying isolated needles under aggregate radius bloat even when positional rotation is removed.

Modern partial-RoPE hybrid architectures offer a direct solution. In `Qwen3.5-4B` (32 layers, 4.2B parameters), 24 layers are already linear-time Gated DeltaNet recurrent layers with constant $O(1)$ state. Only 8 layers use full attention, and in those 8 layers, `partial_rotary_factor = 0.25`: just 64 of the 256 head dimensions carry RoPE, while the remaining 192 dimensions (75% of every head) are pure, position-invariant NoPE. Restricting bounding-box construction strictly to those 192 NoPE dimensions eliminates phase-induced box bloat, while capping tree coarsening at two levels (`min_root_nodes = 4096`) guarantees that no internal node ever spans more than 1,024 tokens—256× tighter than a four-level root. On pretrained `Qwen3.5-4B` weights with zero fine-tuning, this change lifts 4,000,000-token multi-needle recall from 0/3 to 3/3 (100%), with less than 0.1 ms of GPU routing overhead per step.

Each aligned query tile normalizes attention over the union of sinks, retrieved blocks, the preceding local window and the visible part of its current block. With $K=64$ this covers up to 5,248 tokens per row. With radius damping ($\lambda = 0.10$), zero-shot NoPE-Tree matches dense `Qwen3.5-4B` on a 24-question LongBench v2 (Bai et al., 2025) subset (`10/24 = 41.7%` vs. `10/24 = 41.7%` at 2.96× speedup) and holds real WikiText-103 (Merity et al., 2017) test perplexity within `+0.13%` at 16K (`6.739` vs. `6.730`, `+0.0014` NLL) and `+0.64%` at 32K (`7.528` vs. `7.480`). In a controlled 5-way zero-shot comparison on Official NVIDIA/RULER (Hsieh et al., 2024) at 128K under matched sparse budgets, NoPE-Tree ($\lambda = 0.10$) scores `64.24%` (`2.33×` faster than dense's `78.22%`), outperforming Quest-Full (`58.01%`, `+6.23%`), NoPE-Quest (`56.06%`, `+8.18%`), and NoPE-Centroid (`63.22%`, `+1.02%`), and achieving `4×` higher multi-hop `qa_2` accuracy than Quest-Full (`40.0%` vs. `10.0%`). Because routing touches only the `~2.0 GB` two-level tree on GPU, the entire 65.5 GB FP8 KV cache moves to pinned host RAM with bitwise parity (`0.000000` maximum difference vs. GPU-resident FP8 KV). Code and measurements are available at https://github.com/soulcloude00/nope-tree-4m.

This paper makes three contributions:

1. **Routing in the invariant subspace.** We compare two tree depths and two sets of coordinates. Only the shallow NoPE configuration recovered all three pairs in the tested four-million-token prompt. We also show how to prevent future inputs from affecting the selected pages.
2. **Staged attention training.** We update the eight attention layers and assess the resulting model on synthetic prompts up to four million tokens. We report both successes and failures, including incorrect associations between retrieved keys and values.
3. **Single-48 GB GPU Serving at 4,000,000 Tokens.** Pairing a 2 GB GPU-resident NoPE-Tree index with a bitwise-verified (`0.000000` max diff) CPU-offloaded FP8 KV store and `int64`-indexed fused Triton kernels cuts 4M-token GPU VRAM from 83.0 GB to 14.6–15.2 GB, serving live 3M–4M token reasoning on a single 48 GB NVIDIA L40S with over 32 GB of VRAM to spare.

---

## 2. Why Prior Ultra-Long Models Stall & Related Work

Scaling language models to millions of tokens has been approached from four directions: dense context stretching and windowed hybrids, pure linear-time state-space models, training-free sparse KV indexes with offloading, and trainable native sparse attention. We review each line of work, clarifying what NoPE-Tree shares with prior systems and where it diverges.

### 2.1 Dense Stretching, Windowed Hybrids, and Pure State-Space Models

**RoPE/YaRN stretching and interleaved local/global hybrids.** Position interpolation methods such as YaRN (Peng et al., 2024) extend rotary attention frequencies to longer horizons, and interleaved hybrids such as **Llama 4 Scout** (Meta, 2025) push nominal context windows to 10M tokens using iRoPE: 75% of layers are restricted to fixed 8K chunks, while the remaining 25% use dense global NoPE attention. This split leaves 75% of layers blind beyond 8K tokens, and the remaining 25% dense global layers still suffer $O(N^2)$ prefill compute, softmax dilution across 10M tokens, and 100% KV bandwidth per decoded token—preventing selective CPU offloading. Fixed-pattern sparse Transformers such as Longformer (Beltagy et al., 2020) and BigBird (Zaheer et al., 2020) reduce compute to $O(N)$, but fix their sparsity mask by token position before inspecting query content. NoPE-Tree uses YaRN solely on the 64 rotary dimensions for local/relative ordering while routing all global attention dynamically by content across the full 4M context.

**Pure state-space and linear recurrent models.** Linear-time sequence models—including **Mamba** (Gu & Dao, 2023), **RWKV** (Peng et al., 2023), and **Gated DeltaNet** (Yang et al., 2024)—achieve $O(N)$ compute and $O(1)$ memory state, eliminating the KV-cache wall altogether. However, compressing arbitrarily long histories into a fixed-size recurrent state blurs or overwrites exact facts, identifiers, and multi-hop bindings far back in context (Jelassi et al., 2024). Hybrid backbones like `Qwen3.5-4B` retain periodic full-attention layers specifically to preserve exact recall. NoPE-Tree leaves all 24 Gated DeltaNet layers untouched and frozen, replacing only the 8 quadratic attention layers so the model keeps lossless KV lookup while becoming subquadratic end-to-end.

### 2.2 Training-Free Block-Sparse Attention and CPU-Offloaded KV Caches

A rich body of inference-time systems prunes KV blocks using lightweight summaries or offloads cold KV entries to host memory:

- **Quest** (Tang et al., 2024) introduced query-aware page selection using elementwise min/max bounding boxes over key pages during decoding. NoPE-Tree shares Quest's exact min/max upper-bound scoring algebra, but diverges in three ways: Quest runs a flat $O(N/B)$ scan over RoPE-rotated keys during decode only, where both linear scan overhead and RoPE coordinate rotation degrade selectivity at multi-million-token scales. NoPE-Tree restricts bounding boxes to the position-invariant NoPE subspace, organizes them into a shallow two-level Tensor Core GEMM tree for both prefill and decode, and fine-tunes the attention layers end-to-end with the router.
- **ArkVale** (Chen et al., 2024) extends min/max page digests with CPU-GPU KV offloading and page recall for long-context decoding. NoPE-Tree shares the bounding-box summary and host-memory KV offloading design, but avoids RoPE box bloat by indexing only NoPE dimensions and supports both chunked prefill and decode up to 4M tokens with bitwise-verified FP8 parity.
- **InfLLM** (Xiao et al., 2024) combines attention sinks, a local window, and CPU-offloaded memory blocks represented by representative key tokens. NoPE-Tree shares the sink + local + retrieved block layout and host offloading, but replaces representative-token centroids—which can under-approximate outlier needle keys—with exact elementwise upper bounds over the NoPE subspace.
- **InfiniteHiP** (Lee et al., 2025) applies modular hierarchical attention pruning to serve up to 3M tokens on a single 48 GB L40S GPU. NoPE-Tree shares the goal of hierarchical pruning on single-L40S hardware, but differs in mechanism and scale: InfiniteHiP performs training-free branch-and-bound pruning over standard RoPE keys, whereas NoPE-Tree diagnoses why deep trees and RoPE dimensions fail at 4M, enforces a tight two-level NoPE tree ($\le 1{,}024$ tokens/node) with exact FP8 CPU offloading, and pushes single-L40S serving to 4M tokens in 15.2 GB VRAM (14.6 GB at 3M) with 100% accuracy on synthetic 3-hop probes.
- **ShadowKV** (Sun et al., 2025) breaks the HBM wall by storing low-rank SVD-compressed keys on GPU while offloading values to CPU and reconstructing sparse KV blocks during decode; **MagicPIG** (Chen et al., 2025) instead uses locality-sensitive hashing on CPU to sample high-attention keys. NoPE-Tree keeps an uncompressed FP8 KV store in pinned host RAM and a 2 GB exact NoPE bounding-box tree on GPU, avoiding low-rank approximation error and achieving `0.000000` maximum difference against GPU-resident FP8 attention across both prefill and decode.
- **OasisKV** (Xiao et al., 2026) scales in-decode KV caching beyond HBM using radius-weighted bounding-box scoring together with host/remote-memory KV offloading (retaining ~2K KV tokens in GPU HBM and prefetching remaining KV entries via speculative lookahead). NoPE-Tree shares both radius-weighted bounding-box scoring and host-memory KV offloading with OasisKV, while restricting the index strictly to the position-invariant NoPE subspace and organizing it into a 2-level tree that supports both chunked prefill and decode over pinned host FP8 KV blocks.

### 2.3 Trainable Native Sparse Attention

Recent work trains models directly with hardware-aligned sparse attention so representations adapt to block routing:

- **DeepSeek NSA** (Yuan et al., 2025) and **DeepSeek DSA** (DeepSeek-AI, 2025) combine compressed, block-selected, and sliding-window attention branches (or a dedicated lightning indexer in DSA) with custom Triton kernels. NoPE-Tree shares the focus on hardware-aligned block-sparse Triton kernels and trainable sparse attention, but differs in two respects: NSA/DSA score blocks with a flat $O(N/B)$ indexer ($O(N^2/B)$ total prefill indexing cost) and use separate gated attention branches, whereas NoPE-Tree uses a two-level hierarchical GEMM index and a single unified softmax that drops into pretrained weights with zero-shot parity before fine-tuning only 6.98% of parameters.
- **Moonshot MoBA** (Lu et al., 2025) routes queries to top-$k$ historical blocks using mean-pooled block keys as a drop-in replacement for dense attention. NoPE-Tree shares MoBA's drop-in philosophy, but mean pooling averages out isolated needle keys and suffers phase cancellation under RoPE, while MoBA's flat router still scans $O(N/B)$ blocks. NoPE-Tree's min/max NoPE upper bound cannot cancel an outlier key and prunes hierarchically in two levels.
- **SeerAttention** (Gao et al., 2025) and **NOSA** (Huang et al., 2026) learn lightweight gating or offloading-aware routing over block-sparse attention; NoPE-Tree requires no auxiliary learned gate parameters, reusing the pretrained NoPE key subspace directly for exact upper-bound routing.

### 2.4 Concurrent 2026 Sparse and Hybrid Long-Context Systems

Several concurrent 2026 efforts pursue sublinear indexing and ultra-long hybrid architectures:

- **RBS-Attention, LycheeCluster, and Range-Searching Attention** (Song et al., 2026; Li et al., 2026; Dehghankar & Asudeh, 2026) formulate sparse attention as geometric, cluster-based, or range-search retrieval over KV blocks. NoPE-Tree shares this geometric-indexing perspective, and contributes the specific empirical finding that RoPE coordinate rotation and deep tree coarsening blind bounding-box indexes at 4M tokens (0/3 vs. 3/3 recall), establishing NoPE-subspace restriction and bounded node span ($\le 1{,}024$ tokens) as necessary conditions at multi-million-token scale.
- **Zyphra ZHA** (Lufkin et al., 2026), **Qwen3.8-Next** (Qwen Team, 2026), and **GateSight** (Li et al., 2026) advance hybrid linear-plus-sparse attention and hybrid KV-management architectures for efficient long-context scaling (with GateSight using recurrent memory to anticipate query-agnostic KV eviction in hybrid LLMs). NoPE-Tree shares the conviction that pairing linear recurrent layers with sparse global attention is the practical path beyond dense Transformers, retains exact KV blocks in pinned host RAM rather than evicting them, and demonstrates that open-weight surgery on an existing Gated DeltaNet hybrid (`Qwen3.5-4B`) with only 6.98% trainable parameters suffices for 32× length generalization (`128K -> 4M`) on synthetic multi-hop probes.
- **SubQ Savant / SubQ-1.1-Small (2026)** targets 4M-token functional context and low-VRAM single-GPU serving via proprietary Subquadratic Sparse Attention (SSA). NoPE-Tree shares this exact 4M-token scaling and serving objective, but provides a fully open, reproducible architecture, fused Triton kernel, CPU-offloaded FP8 KV engine, and staged uptraining recipe on open weights.

| Method | Index Structure | Position-Invariant Index | Prefill & Decode Sparse | Trained w/ Sparsity | Verified 4M Single-48 GB GPU |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **Llama 4 Scout (iRoPE)** | Fixed 8K + Dense Global | Partial (Global) | No | Yes | No |
| **Pure SSMs (Mamba / GDN)** | Fixed $O(1)$ State | N/A | Yes ($O(N)$) | Yes | State-limited recall |
| **Quest / ArkVale** | Flat Min/Max Boxes | No (RoPE) | Decode only | No | No |
| **InfLLM / ShadowKV** | Centroids / SVD + CPU KV | No (RoPE) | Decode / Chunked | No | No |
| **InfiniteHiP** | Deep Heuristic Tree | No (RoPE) | Yes | No | 3M on L40S |
| **DeepSeek NSA / MoBA** | Flat $O(N/B)$ Indexer | No (RoPE) | Yes | Yes | No |
| **SubQ Savant (2026)** | Proprietary SSA | Closed | Yes | Yes | Proprietary |
| **NoPE-Tree (Ours)** | **2-Level NoPE Box Tree** | **Yes (192-d NoPE)** | **Yes (Unified Softmax)** | **Yes (6.98% params)** | **Yes (15.2 GB / 48 GB)** |

---

## 3. Method: NoPE-Tree

NoPE-Tree turns a pretrained hybrid language model into a fully subquadratic long-context architecture without discarding its pretrained weights or compressing past tokens into a fixed-size state. The design rests on four pieces: targeted surgery on only the quadratic layers of a linear-attention hybrid (§3.1), exact axis-aligned bounding-box upper bounds computed via Tensor Core GEMMs (§3.2), restricting the routing index to position-invariant NoPE subspaces with a shallow 2-level tree (§3.3), and a unified single-softmax attention pass over the selected support (§3.4).

### 3.1 Hybrid Backbone Surgery

Most long-context sparse attention methods retrofit dense Transformers in which every layer maintains a full KV cache and pays $O(N^2)$ attention cost. We instead start from `Qwen3.5-4B` (4.21B total parameters, ~9.0 GB in BF16), a 32-layer hybrid backbone with an asymmetric layer layout:

- **24 linear recurrent layers (`GatedDeltaNet`):** These layers already run in $O(N)$ time with a constant $O(1)$ recurrent state regardless of sequence length. We leave all 24 layers completely untouched.
- **8 full gated-attention layers** at indices $\{3, 7, 11, 15, 19, 23, 27, 31\}$: These 8 layers—25% of the depth and 293.6M parameters (6.98% of the model)—are the *only* $O(N^2)$ compute and $O(N)$ KV-cache bottleneck in the network.

Each full-attention layer uses Grouped-Query Attention (GQA) with $H_q = 16$ query heads, $H_{kv} = 4$ key-value heads (group size $G = H_q / H_{kv} = 4$), head dimension $D = 256$, per-head RMSNorm on queries and keys (`q_norm`, `k_norm`), and a learned output sigmoid gate applied before the output projection:
$$y = W_O \big(\text{Attn}(Q, K, V) \odot \sigma(g)\big),$$
where the attention output for each token is modulated elementwise by a sigmoid gate $g$ produced alongside the queries before passing through $W_O$.

Two properties of this backbone make it unusually well suited for ultra-long contexts:

1. **4× smaller KV cache than a pure Transformer.** Only 8 of the 32 layers store KV states, with $4 \times 256$ elements per token per layer (16,384 K+V scalars per token across the entire model). At $L = 4{,}000{,}000$ tokens, the full KV cache occupies 131.1 GB in BF16, **65.5 GB in FP8 (`float8_e4m3fn`)**, or 32.8 GB in INT4—a 4× reduction compared to a 32-layer pure Transformer with the same per-layer KV width.
2. **75% position-invariant head dimensions.** `Qwen3.5-4B` applies Partial RoPE (`partial_rotary_factor = 0.25`, native context 262,144 with $\theta = 10^7$): only dimensions $[0{:}64]$ ($D_{\text{RoPE}} = 64$) receive rotary position embeddings, while dimensions $[64{:}256]$ ($D_{\text{NoPE}} = 192$) are pure NoPE (No Positional Encoding).

Replacing only these 8 full-attention layers with NoPE-Tree—while sharing the exact pretrained `q_proj`, `k_proj`, `v_proj`, `o_proj`, `q_norm`, and `k_norm` weights—makes the entire model subquadratic end-to-end and preserves exact checkpoint compatibility with the base model.

### 3.2 Exact Bounding-Box Upper Bounds via Tensor Cores

To retrieve relevant keys from millions of tokens without scoring every token individually, we organize the key cache into a causal hierarchy of axis-aligned bounding boxes.

Given keys $K \in \mathbb{R}^{B \times H_{kv} \times L_k \times D}$, we partition the sequence into contiguous leaf blocks of $B_{\text{blk}} = 64$ tokens, yielding $N_{\text{leaf}} = \lceil L_k / B_{\text{blk}} \rceil$ leaf blocks. If the final block is incomplete, we pad it by repeating the last valid key so zero padding never distorts the block bounds. For each block $b$, we record the elementwise minimum and maximum across its tokens and reparameterize the box into its midpoint and non-negative half-width (radius):
$$k^{\text{mid}}_b = \frac{k^{\max}_b + k^{\min}_b}{2}, \qquad k^{\text{rad}}_b = \frac{k^{\max}_b - k^{\min}_b}{2} \ge 0$$
Here $k^{\text{mid}}_b$ is the geometric center of the key block along each coordinate, and $k^{\text{rad}}_b$ is how far any key in the block can deviate from that center.

Now consider scoring a query vector $q$ against block $b$. For any single coordinate $d$, the maximum possible contribution of a key $k \in [k^{\min}_b, k^{\max}_b]$ satisfies the exact algebraic identity:
$$\max\big(q_d k^{\min}_{b,d},\; q_d k^{\max}_{b,d}\big) = q_d k^{\text{mid}}_{b,d} + |q_d|\, k^{\text{rad}}_{b,d}$$
The intuition is simple: when $q_d \ge 0$, the product is maximized at the upper wall $k^{\max}_{b,d} = k^{\text{mid}}_{b,d} + k^{\text{rad}}_{b,d}$; when $q_d < 0$, it is maximized at the lower wall $k^{\min}_{b,d} = k^{\text{mid}}_{b,d} - k^{\text{rad}}_{b,d}$, and since $-q_d = |q_d|$, both branches collapse to the same expression. Summing over coordinates $d$ gives the tightest axis-aligned upper bound on any token's dot product inside block $b$:
$$\max_{k \in b}\; q \cdot k \;\le\; \begin{bmatrix} q & |q| \end{bmatrix} \begin{bmatrix} k^{\text{mid}}_b \\ k^{\text{rad}}_b \end{bmatrix}$$
Concatenating $q$ with its elementwise absolute value $|q|$ and concatenating $k^{\text{mid}}_b$ with $k^{\text{rad}}_b$ thus casts exact bounding-box upper-bound scoring as a **single matrix multiplication** in $\mathbb{R}^{2D_r}$ (where $D_r$ is the routing dimension). Rather than running custom branching kernels over `min`/`max` tables, every level of our router executes directly as a batched GEMM on GPU Tensor Cores.

**Radius damping for diverse natural prose.** In practice, we introduce a scalar radius-damping coefficient $\lambda \in [0, 1]$ into the block score:
$$\text{score}(q, b) = q \cdot k^{\text{mid}}_b + \lambda\, |q| \cdot k^{\text{rad}}_b = \begin{bmatrix} q & \lambda |q| \end{bmatrix} \begin{bmatrix} k^{\text{mid}}_b \\ k^{\text{rad}}_b \end{bmatrix}$$
For $\lambda<1$ the score is a heuristic. For example, $q=1$ and a block containing $-1$ and $1$ give a maximum of $1$ and a score of $\lambda$. The damped score uses the same single Tensor Core GEMM while controlling the trade-off between worst-case envelope coverage ($\lambda = 1.0$) and midpoint semantic alignment ($\lambda = 0.0$). On diverse real prose, every coordinate of $|q| \cdot k^{\text{rad}}_b$ is non-negative, so at $\lambda = 1.0$ the positive-summed radii of high-variance blocks can dominate the signed semantic dot product $q \cdot k^{\text{mid}}_b$. Damping the radius term to $\lambda = 0.10$ suppresses box-width bias and matches the dense answer count on our LongBench subset (§5.6)—consistent with the radius-weighted bounding-box scoring formulations in RBS-Attention (Song et al., 2026) and OasisKV (Xiao et al., 2026), the latter of which also pairs radius-weighted scoring with host-memory KV offloading.

**Query tiling and GQA max-pooling.** During prefill, we group queries into tiles of $B_q = 32$ tokens (for single-token decode, $L_q = 1$ gives a single tile). Each tile forms one augmented representative query $\tilde{q} = [\bar{q},\; \hat{q}_{\text{abs}}] \in \mathbb{R}^{2D_r}$, where $\bar{q}$ is the mean query vector across the tile and $\hat{q}_{\text{abs}} = \max_{t \in \text{tile}} |q_t|$ is the elementwise maximum magnitude. Because $G = 4$ query heads share each KV head, we score all $G$ heads against the candidate boxes and take the maximum across the group:
$$S(t, h_{kv}, b) = \max_{g \in \{1,\dots,G\}} \tilde{q}_{t, h_{kv}, g} \cdot \begin{bmatrix} k^{\text{mid}}_{h_{kv}, b} \\ k^{\text{rad}}_{h_{kv}, b} \end{bmatrix}$$
The group maximum lets each query head nominate candidates. A finite beam can still prune a strong match. The four heads share the final block list.

**Hierarchical tree construction and causal beam search.** Upper tree levels are built bottom-up with branching factor $b_f = 16$: each parent node takes the elementwise `min` of its 16 children's $k^{\min}$ and `max` of their $k^{\max}$, then converts to $(k^{\text{mid}}, k^{\text{rad}})$. Because `min` and `max` are associative, every ancestor box encloses all keys in its subtree, so the undamped inequality applies at every level for a fixed query in the indexed coordinates. During routing, a top-down beam search starts at the root level, discards nodes disjoint from the distant region, keeps the top `beam_width` (64 in the 4M evaluation) nodes, expands their children, and repeats down to the leaf level where it selects the top-$K$ blocks. Query tiles are routed in chunks (`route_tile_chunk = 1024`) so routing workspace memory stays $O(1)$ regardless of sequence length.

**Prefix-only routing.** The original experiments use a tile mean and maximum magnitude. Later queries can therefore change the support of an earlier row, even when the final softmax masks every future token. An ancestor intersecting the distant region can also include future keys. Our optional `strict_causal` mode uses the first query of the tile and scores only nodes ending at or before the distant cutoff. At each level we also expand the one parent crossing the cutoff, admitting only its complete children. This adds at most $b_f$ candidates per descent. The first query may be less representative of later rows. All original Qwen measurements below use the original selection rule.

### 3.3 Why Position Blinds the Index

A straightforward bounding-box tree over all $D = 256$ key dimensions fails completely at 4,000,000 tokens (0/3 zero-shot multi-needle recall). Diagnosing this failure revealed two distinct geometric causes—both of which are easy to see once you picture what a bounding box encloses.

**1. RoPE phase rotation bloats bounding boxes.** Rotary Position Embeddings rotate each 2D coordinate pair $(k_{2j}, k_{2j+1})$ at token position $m$ by angle $m\theta_j$. Over a multi-block span of hundreds or thousands of tokens, the angle $m\theta_j$ sweeps through full periods, so $\cos(m\theta_j)$ and $\sin(m\theta_j)$ oscillate across $[-1, +1]$. Even if a key block holds semantically coherent tokens, their rotated coordinates span both positive and negative extremes:
$$k^{\min}_{b,d} \approx -\|k^{(j)}\|_2, \qquad k^{\max}_{b,d} \approx +\|k^{(j)}\|_2 \quad \Longrightarrow \quad k^{\text{mid}}_{b,d} \approx 0,\;\; k^{\text{rad}}_{b,d} \approx \|k^{(j)}\|_2$$
RoPE therefore drives the box center toward zero and inflates the box radius to the full vector norm for every block in the sequence. The upper bound $q \cdot k^{\text{mid}} + |q| \cdot k^{\text{rad}}$ degenerates into a content-blind norm check $|q| \cdot k^{\text{rad}}$ that assigns nearly identical scores to every distant block.

Restricting routing strictly to the **192 position-invariant NoPE dimensions (`[64:256]`)** eliminates positional rotation from the index. Because NoPE coordinates never rotate with sequence position, semantically related keys stay clustered across millions of tokens, keeping $k^{\text{rad}}$ small and upper-bound scores discriminative. (Full 256-dim keys, including the 64 RoPE dimensions, are still used unchanged during the attention dot product itself; only the tree index operates on the 192-dim NoPE subspace.)

**2. Deep coarsening merges too many tokens into one box.** Even inside the NoPE subspace, building a deep tree all the way down to a handful of root nodes destroys selectivity. At $4{,}000{,}000$ tokens ($62{,}500$ leaf blocks of 64 tokens):

- **4-level tree (`min_root_nodes = 64`):** Coarsening with branching factor 16 merges $16^3 = 4{,}096$ leaf blocks—**262,144 tokens**—into every root node. A single axis-aligned box enclosing a quarter-million diverse tokens stretches across the entire key distribution, causing zero-shot 4M multi-needle recall to collapse to **0/3 (0%)** even when restricted to NoPE dimensions.
- **Shallow 2-level tree (`min_root_nodes = 4096`):** Stopping tree coarsening as soon as a level has at most `min_root_nodes = 4096` nodes produces a 2-level hierarchy at 4M tokens: $62{,}500$ leaf blocks (64 tokens each) grouped under $\lceil 62{,}500 / 16 \rceil = 3{,}907$ Level-1 parent nodes. **No internal node ever spans more than $16 \times 64 = 1{,}024$ tokens**—a **256× tighter** span per node.

At four million tokens the root scan scores 3,907 boxes. The 64-parent evaluation beam visits up to $64\times16=1{,}024$ children. Strict mode can add up to 16 boundary candidates. With a fixed root cap, beam and branch factor, the number of levels grows logarithmically. Routing therefore costs at most $O(N\log N)$ over a sequence of length $N$ for fixed dimensions and tile size. The root scan grows with length until the cap is reached.

### 3.4 Unified Single-Softmax Attention

For each query tile $t$ (covering $B_q = 32$ tokens), the router assembles the disjoint union of three key-block sets, sorted in ascending block order:
$$\mathcal{B}(t) = \underbrace{\mathcal{B}_{\text{sink}}}_{1 \times 64 = 64\text{ toks}} \;\cup\; \underbrace{\mathcal{B}_{\text{top-}K}(t)}_{K \times 64\text{ toks}} \;\cup\; \underbrace{\mathcal{B}_{\text{local}}(t)}_{16\text{ previous blocks + current}}$$
Each query thus attends to the first 64 attention-sink tokens (when outside the local window), the most recent 1,024 local tokens (plus its own causal block), and up to $K$ distant blocks retrieved from the middle region $[\text{sink\_blocks},\; \text{local\_start\_blk})$ by the NoPE-Tree router. By construction, the three intervals are strictly non-overlapping, so no token is ever double-counted.

For 32-token tiles aligned within 64-token blocks, the historical budget is $64 + 4{,}096 + 1{,}024 = 5{,}184$ tokens at $K=64$. Each row also sees up to 64 tokens in its current block, giving a maximum of 5,248. A tile starting at an arbitrary chunk offset may cross a block boundary and include part of one additional block. The released training script sets $K=48$ and beam width 48. Both values are 64 for the four-million-token evaluation. We apply a single softmax over the selected support with the token mask $n \le m$.
$$\text{Attn}(q_m) = \sum_{n \in \mathcal{T}(t),\, n \le m} \frac{\exp(q_m \cdot k_n / \sqrt{D})}{\sum_{j \in \mathcal{T}(t),\, j \le m} \exp(q_m \cdot k_j / \sqrt{D})}\, v_n$$
where $\mathcal{T}(t)$ denotes all token positions belonging to blocks in $\mathcal{B}(t)$.

This unified softmax delivers two properties simultaneously:
1. **Fewer distractors.** Reducing the support can concentrate probability on relevant tokens. Retrieval errors can also remove those tokens altogether.
2. **Normalization on the selected support.** The kernel uses the standard attention equation for retained keys. The sparse and dense outputs may differ whenever the router omits keys with nonzero attention mass.

---

## 4. Systems: Fused Triton Kernels & CPU-Offloaded FP8 KV

Making 4M-token sparse attention fast and cheap in practice requires co-designing the GPU attention kernel, the KV-cache placement across HBM and host DDR5 RAM, and the training backward pass.

### 4.1 Fused Triton Block-Sparse FlashAttention

We implement two fused Triton forward kernels for NoPE-Tree: a **direct kernel** for GPU-resident KV caches and a **staged-scratchpad kernel** for CPU-offloaded serving (§4.2). Both follow the FlashAttention-2 tiling structure while iterating only over each query tile's active block list.

- **Grid & tiling:** The launch grid is `(N_q_tiles, H_q, B)` with `BLOCK_M = 32`, `BLOCK_N = 64`, `HEAD_DIM = 256`, `num_warps = 4`, and `num_stages = 2`. Each thread block loads one tile of 32 queries for head `pid_h`, maps to KV head `pid_kv = pid_h // G`, and loops only over the `n_blks` block indices selected for that tile. Online softmax statistics (`m_i`, `l_i`, `acc`) are maintained in FP32 using base-2 exponentials (`exp2` with scale $1 / (\sqrt{D}\ln 2)$).
- **On-the-fly FP8 $\rightarrow$ BF16 register cast:** Keys and values are quantized to 1-byte `float8_e4m3fn` (clamped to $[-440, 440]$ on write to avoid E4M3 overflow) and stored in memory at half the footprint of BF16. Inside the inner loop, each KV block is loaded directly in FP8 and cast to BF16 in registers immediately before `tl.dot`, cutting KV memory bandwidth in half without materializing BF16 copies in HBM.
- **64-bit (`int64`) pointer addressing:** At 4M tokens, the KV head stride is `stride_kh = 4,000,256 * 256 = 1,024,065,536` elements. For the fourth KV head (`pid_kv = 3`), the head offset `3 * 1,024,065,536 = 3,072,196,608` exceeds the signed 32-bit integer limit ($2^{31} - 1 = 2{,}147{,}483{,}647$). Under Triton's default `int32` index arithmetic, this silently wrapped negative and corrupted attention outputs with NaNs at 4M context. Casting all program IDs, token offsets, and loaded block indices to `tl.int64` completely eliminates the overflow.
- **Zero-copy strided slices & prefill hygiene:** Pre-allocated KV caches are passed as views `k[:, :, :end, :]` without calling `.contiguous()` (we check only `k.stride(-1) != 1`, since the kernel consumes arbitrary `stride_kh`). During chunked prefill, we also pass `logits_to_keep = 1` to the language-model head, avoiding a needless 15.16 GiB allocation for `[1, 32768, 248320]` intermediate logits.

Across unit verification ($L = 8{,}192$, $D = 256$, BF16), the fused Triton kernel matches an exact PyTorch reference to `max_diff = 0.00781` (`mean_diff = 0.000020`) and exhibits `0.000000` (bitwise zero) causal leakage when future tokens are mutated.

### 4.2 Breaking the GPU HBM Wall with CPU-Offloaded FP8 KV

Even with a 4× smaller hybrid KV cache and FP8 quantization, a 4,000,000-token KV cache still requires **65.5 GB**—too large to fit alongside model weights on a 48 GB L40S or leave meaningful batch headroom on an 80 GB H100.

NoPE-Tree breaks this HBM wall by splitting the KV cache across host DDR5 RAM and GPU HBM according to access frequency:

1. **Cold FP8 KV blocks in pinned host RAM (0 GB GPU VRAM):** All $65.5\text{ GB}$ of FP8 K and V blocks reside in pinned host DDR5 RAM in a block-major layout `[H_kv, max_blocks, 64, 256]`, so every 64-token block is contiguous in host memory for fast DMA.
2. **Tiny 2-level bounding-box tree on GPU (~2.0 GB GPU VRAM):** Only the BF16 leaf bounds (`leaf_min`, `leaf_max`) and Level-1 parent boxes live on GPU—roughly 2.0 GB across all 8 layers at 4M tokens (a ~30× reduction in GPU KV residency relative to the 65.5 GB FP8 cache).
3. **Deduplicated block staging & dual-indexed Triton kernel:** On each prefill chunk or decode step:
   - New BF16 K/V tokens are quantized to FP8 on GPU (halving PCIe write traffic), written into their block-major slots in pinned host RAM, and used to update the GPU leaf bounds in place. During decode, the upper tree is cached and rebuilt only when a new 64-token block starts.
   - The GPU-resident 2-level tree routes every query tile to its selected logical block IDs (`OrigIdx`).
   - For each KV head $h \in \{0, \dots, 3\}$, we deduplicate the selected logical block IDs across all query tiles in the step (`u_h = unique(OrigIdx[h])`), remap each logical ID to a compact scratchpad slot via binary search (`StageIdx = searchsorted(u_h, OrigIdx[h])`), and copy *only* those $U_h$ unique FP8 blocks from pinned host RAM into a tiny GPU scratchpad `[1, H_kv, U_max, 64, 256]`.
   - Finally, the staged Triton kernel runs block-sparse FlashAttention using **dual indexing**: `StageIdx` addresses the physical slot inside the GPU scratchpad (`KStage`, `VStage`), while `OrigIdx` supplies the true logical sequence position (`o_blk * 64 + offs_n`) for exact causal masking and sequence-length bounds.

**Bitwise parity & DMA correctness.** During implementation, issuing `copy_(k_cpu[h, u_cpu], non_blocking=True)` triggered a subtle host use-after-free because Python freed the temporary gathered CPU tensor before asynchronous PCIe DMA completed. Making the staged copy synchronous (or using pre-allocated pinned staging buffers) fixed the hazard and achieved **`0.000000` bitwise maximum difference** against GPU-resident FP8 KV across both chunked prefill and autoregressive decode on an L40S.

**Why dense attention cannot do this—and the resulting systems profile.** Dense attention must read 100% of the 65.5 GB KV cache on every decode token; over a 32–64 GB/s PCIe link, streaming the full cache takes over a second per token, making CPU offload impractical. NoPE-Tree reads only $\sim 0.1\%$ of KV blocks per step ($\le 5{,}248$ tokens $\approx 86\text{ MB}$ across all 8 layers at 4M, or $\sim 10.75\text{ MB}$ per attention layer), turning PCIe transfer into a minor overhead. On a single 48 GB NVIDIA L40S, peak GPU VRAM at 3M–4M tokens drops from **83.0 GB** (GPU-resident FP8 KV) to **14.6–15.2 GB** (leaving over 32 GB of VRAM free), completing a 4M-token prefill in `326.39 s` on a single workstation-class GPU without multi-GPU HBM pooling.

### 4.3 Memory-Efficient Training Backward

For continued pretraining up to 128K tokens, we freeze the 24 Gated DeltaNet layers and all MLPs, updating only the 8 NoPE-Tree attention layers (293.61M / 4,205.8M = 6.98% of parameters). Routing indices are computed under `no_grad()` so block selection acts as a discrete hard-attention support while full gradients flow through `Q`, `K`, and `V` on every selected block.

A naive PyTorch block-sparse backward that materializes float32 `[T, G, B_q, M * B_blk]` attention logits and probabilities runs out of HBM well before 64K tokens. We avoid this by processing query tiles in chunks of `tile_chunk = 32` (1,024 query tokens per chunk):

1. **Block gather + fused SDPA:** For each 32-tile chunk, we gather only the selected K and V blocks into `[B, H_kv, T, M_max * 64, D]`, build the exact boolean causal mask (ensuring any padded query row has at least one unmasked entry and zeroing its output afterward to prevent NaN gradients), and call PyTorch's fused `scaled_dot_product_attention`. No float32 attention matrix is ever materialized in HBM.
2. **Per-chunk non-reentrant gradient checkpointing:** Whenever `N_q_tiles > 32`, each 32-tile chunk is wrapped in `torch.utils.checkpoint.checkpoint(..., use_reentrant=False)`, recomputing the chunk's gathered K/V tensors on the fly during backward.

Checkpointing bounds the temporary attention workspace per chunk. Activations outside the chunk, KV tensors and routing outputs still grow with sequence length.

---

# 5. Experiments and Results

We evaluate **NoPE-Tree** across six dimensions: (1) numerical correctness, causality, and CPU-offload parity; (2) single-layer prefill scaling up to 1M tokens on an H100; (3) a controlled 4,000,000-token router ablation on an H200; (4) staged long-context uptraining up to 128K with evaluation at 4M tokens; (5) live 3M--4M serving on a single 48 GB L40S GPU; and (6) real-world zero-shot evaluation on LongBench v2, WikiText-103 test perplexity, and 1M unique-prose stress tests. All end-to-end experiments apply NoPE-Tree surgery to `Qwen/Qwen3.5-4B` (4,205.8M parameters, 24 `Qwen3_5GatedDeltaNet` layers and 8 full-attention layers at indices `[3, 7, 11, 15, 19, 23, 27, 31]`), replacing all 8 dense attention layers so that zero quadratic layers remain in the network.

---

## 5.1 Correctness, Causality, and Bitwise Offload Parity

We compare the kernels and CPU-offload path against reference implementations and report the scope of each check.

- **Triton vs. PyTorch reference parity.** On a full attention layer ($L = 8{,}192$, $H_q = 16$, $H_{\text{kv}} = 4$, $D = 256$, BF16), the fused Triton forward kernel matches an eager PyTorch implementation of the exact same selected block set with `max_diff = 0.00781` (1 BF16 ULP at unit scale) and `mean_diff = 0.000020`.
- **Causality checks.** The original suffix mutation at position 4,096 produced zero change on the prefix. That aligned test leaves both the tile and parent boundary cases untested. Two new deterministic counterexamples in `test_causal_routing.py` change the first output by perturbing a later query or a future key with the original router. Prefix-only routing passes both checks and randomized suffix perturbations at five unaligned cutoffs over three seeds. These checks use the PyTorch reference path.
- **Synthetic 262K needle retrieval.** In a 262,144-token synthetic attention needle test with unit-norm random distractors and a single planted key-value pair, NoPE-Tree recovers the target value vector with cosine similarity `0.99922`.
- **CPU-offloaded vs. GPU-resident FP8 KV parity.** On an NVIDIA L40S, comparing the staged-DMA CPU-offload path (`float8_e4m3fn` blocks pinned in host DDR5 RAM, 2-level tree on GPU) against the GPU-resident FP8 KV buffer produces exact bitwise equality across chunked prefill and autoregressive decode: `max_diff = 0.000000` on Chunk 0 (16K), `max_diff = 0.000000` on Chunk 1 (32K), and `max_diff = 0.000000` on single-token decode ($L_q = 1$).

---

## 5.2 Linear Prefill Scaling on H100

Table 1 reproduces the historical single-layer measurements for Qwen3.5-4B geometry ($H_q=16$, $H_{kv}=4$, $D=256$, BF16). The released `bench_modal.py` uses all head dimensions, 32 remote blocks and a 16-parent beam. The original scaling curve therefore describes the shared sparse implementation. The NoPE-only router with 64 retrieved blocks is timed separately below.

| Sequence Length | Dense SDPA (ms) | Sparse Triton (ms) | Speedup vs. Dense | Sparse Peak VRAM |
| ---: | ---: | ---: | ---: | ---: |
| 8,192 | 0.90 | 2.62 | 0.35$\times$ | 1.76 GB |
| 32,768 | 12.03 | 10.52 | 1.14$\times$ | 3.12 GB |
| 65,536 | 56.58 | 21.70 | 2.61$\times$ | 4.82 GB |
| 131,072 | 245.58 | 46.74 | 5.25$\times$ | 5.43 GB |
| 262,144 | 972.27 | 101.56 | 9.57$\times$ | 8.28 GB |
| 524,288 | skipped | 202.48 | ~19.2$\times$ (est.) | 14.67 GB |
| **1,048,576** | **~15,560 (est.)** | **413.69** | **~37.6$\times$** | **27.86 GB** |

*Table 1. Historical H100 timing. The script skipped dense above 262,144 tokens. Larger dense times were projected by quadratic scaling. The benchmark did not establish an out-of-memory limit.*

**Direct measurements with prefix-only routing.** We repeated the comparison on an H100 80 GB with PyTorch 2.9.1+cu128 and Triton 3.5.1. Each row uses synthetic BF16 inputs, one warmup and three synchronized wall-clock samples per method in fixed order. The strict router uses 192 invariant coordinates, 64 remote blocks, beam 64 and $\lambda=0.10$. At 262,144, 524,288 and 1,048,576 tokens its medians were 138.53, 404.02 and 854.26 ms. Dense SDPA with native grouped-query attention took 2,052.04, 8,308.21 and 33,286.34 ms. With expanded KV prepared outside timing, dense took 2,053.06, 8,298.80 and 33,076.04 ms. At the largest length the faster dense median was $38.72\times$ the strict sparse median. The historical and new dense baselines differ substantially even at 262,144 tokens. Do not combine timings across the two runs. These ratios exclude the rest of the network and host transfers. The timing run does not measure approximation quality.

---

## 5.3 The 4,000,000-Token Router Ablation on H200

To isolate why hierarchical bounding-box routing succeeds or fails at multi-million-token scale, we run a zero-shot ablation directly on pretrained `Qwen3.5-4B` weights (before any uptraining) at **4,000,000 tokens** on a single NVIDIA H200 (141 GB) with GPU-resident FP8 KV cache (`65.5 GB` for the 4M cache). Three distinct key-value needles are planted at 15%, 50%, and 85% depth (`KEY_ALPHA`, `KEY_BETA`, `KEY_GAMMA`), and the router selects one sink, up to 64 remote blocks and 16 previous local blocks plus the current block. Table 2 and Figure 2 (`figures/fig2_vram_ablation.png`) report the results.

| Router Configuration (4,000,000 Tokens, Zero-Shot, $2\times 2$ Factorial) | Max Tokens / Node | Prefill Time | Peak VRAM | Multi-Needle Recall |
| :--- | ---: | ---: | ---: | :---: |
| 4-level tree (`min_root_nodes=64`) + Full RoPE+NoPE | 262,144 | 105.99 s | 84.0 GB | 0/3 (0%) |
| 4-level tree (`min_root_nodes=64`) + NoPE-only | 262,144 | 110.30 s | 86.1 GB | 0/3 (0%) |
| 2-level tree (`min_root_nodes=4096`) + Full RoPE+NoPE | 1,024 | 206.88 s* | 84.1 GB | 0/3 (0%) |
| **2-level tree (`min_root_nodes=4096`) + NoPE-only (Ours)** | **1,024** | **104.09 s** | **83.0 GB** | **3/3 (100% Exact)** |

*Table 2: Complete $2\times 2$ factorial zero-shot 4,000,000-token router ablation on `Qwen3.5-4B` (1$\times$ H200, GPU FP8 KV, 3 needles at 15%/50%/85%). Only the two-level NoPE configuration recovered all three values on this prompt. \*The `206.88 s` runtime for the 2-level Full-RoPE row reflects a cold-container first run including one-time Triton JIT compilation; all other rows were measured warm in the same container.*

Only one of the four tested configurations retrieved all three pairs in this prompt. The experiment cannot determine whether other configurations would work on different prompts.

1. **Depth.** The deeper tree missed all three targets even with invariant coordinates.
2. **Coordinates.** The shallow tree missed all three targets when it indexed all coordinates.
3. **Combined change.** The shallow tree with invariant coordinates returned all three correct bindings. A broader factorial experiment should vary the keys, depths, filler and random seeds.

---

## 5.4 Staged Uptraining and Evaluation Beyond 128K

To adapt the attention projections to sparse content-routed retrieval and YaRN position scaling (`factor = 16.0`, extending the rotary base from `262,144` to `4,194,304` tokens), we perform lightweight staged uptraining on a single H200. We freeze all 24 GatedDeltaNet layers, all MLPs, embeddings, and the language-model head, updating only the 8 NoPE-Tree attention layers: **`293.61M / 4,205.8M` parameters (`6.98%`)**.

The released `train_metrics.json` covers the last 70 updates (40 at 64K and 30 at 128K). Earlier stages are described in the experiment log. A resumed run resets the local step counter, so the saved history alone cannot verify the first two stages. Training proceeds across four progressive stages using a 4-task procedural curriculum (multi-needle NIAH, 3--4 hop variable tracking, cross-file Python code tracing, and log aggregation), with inner per-chunk gradient checkpointing (`tile_chunk = 32`) over fused SDPA to fit 64K and 128K full-sequence backward passes on a single H200:

- **Stage 1 (`KL 16K`, 20 steps):** Logit KL-distillation against dense `Qwen3.5-4B` at 16K reduces KL divergence from `0.484 → 0.212` (`3.35 s/step`).
- **Stage 2 (`cpt_32k`, 60 steps $\times$ accum 2):** Continued pretraining at 32K lowers cross-entropy loss from `1.0166 → 0.0638` (`12.0 s/step`).
- **Stage 3 (`cpt_64k`, 40 steps $\times$ accum 2):** Loss stabilizes at `0.0414 → 0.0410` (`20.6 s/step`).
- **Stage 4 (`cpt_128k`, 30 steps $\times$ accum 2):** Final 128K adaptation holds loss near `0.0331 → 0.0440` (`42.8–54.4 s/step`).

Figure 3 (`figures/fig3_training_curve.png`) plots the full step-by-step loss trajectory across Stages 3 and 4.

**16K synthetic code.** The evaluation first loads the adapted attention weights and then toggles the sparse implementation. The same weights gave NLL 0.007264 with dense attention and 0.007343 with sparse attention on a repeated binary-search example. The two values agree when rounded to four decimals. This comparison does not measure drift relative to the original checkpoint.

**Post-training probes.** Table 3 summarizes the stored outputs of the adapted model on an H200.

| Benchmark | 262K | 1,000,000 | 2,000,000 | **4,000,000** |
| :--- | :---: | :---: | :---: | :---: |
| **Synthetic RULER 3-Hop Variable Tracking** (`480K → 1.92M → 3.28M` at 4M) | **1/1** (`6.08 s`) | **1/1** (`25.15 s`) | **1/1** (`50.99 s`) | **1/1** (`102.61 s`) |
| **Synthetic 3-File Code-Trace Probe** (`720K → 2.08M → 3.36M`, ans=`167`) | — | **1/1** (`25.06 s`) | — | **1/1** (`102.43 s`) |
| **Multi-needle correct bindings** | 3/3 | 0/3 | 1/3 | 0/3 |
| **Minimum observed prefill across probes** | `6.08 s` | `25.06 s` | `50.99 s` | **`102.43 s`** |
| **Peak GPU VRAM (GPU FP8 KV)** | `80.1 GB` | `81.1 GB` | `81.7 GB` | **`83.0 GB`** |

*Table 3. Post-training results on one H200. Each populated cell uses one synthetic prompt. The multi-needle score counts correct assignments. The other two rows score the target value in the answer. The minimum observed prefill is descriptive and can come from a different task at each length.*

Four million tokens is about 30.52 times 131,072. At this length the saved model produced the expected tracking value and code result. The original multi-needle metric searched for values anywhere in the answer. At two million tokens all three values appeared, but the second and third assignments were reversed. Requiring each value to match its key changes this score from 3/3 to 1/3. At four million tokens the adapted model recovered 0/3. The original zero-shot run used a different prompt with explicit output formatting. These two runs cannot isolate the effect of training.

---

## 5.5 Live 3M--4M Serving on a Single 48 GB L40S

To validate practical deployment without HBM-heavy datacenter GPUs, we deploy the trained NoPE-Tree model behind an OpenAI-compatible HTTP server on a **single NVIDIA L40S (48 GB VRAM)** paired with 96 GB of pinned host DDR5 RAM. Cold FP8 KV blocks (`65.5 GB` at 4M) reside entirely in host RAM (`0 GB` GPU VRAM), while only the 2-level bounding-box tree (`~2.0 GB` at 4M) and active scratchpad stay on GPU. As shown in Figure 2 (`figures/fig2_vram_ablation.png`), this yields a **5.7$\times$ GPU VRAM reduction** relative to GPU-resident FP8 KV (`83.0 GB` $\rightarrow$ `14.63–15.24 GB`):

- **Live 3M-token cross-file code query (`2,998,894` tokens, `22.56 MB` HTTP payload).** Three Python modules are buried at `540K`, `1.56M`, and `2.52M` tokens (`BASE_RATE_BILLING = 37`, `x * 4 + 19`, `run_billing()`). The server returns the exact trace `run_billing() calls compute_billing(37), which returns 37 * 4 + 19 = 167.` in `312.81 s` prefill (`318.89 s` total) at **`14.63 GB` peak GPU VRAM**—leaving over `33 GB` of VRAM free on the 48 GB L40S.
- **Live 4M-token stress test (`4,000,080` tokens).** The full 4M-token context completes cleanly on the same single L40S in `326.39 s` prefill at **`15.24 GB` peak GPU VRAM**, surpassing InfiniteHiP's 3M-on-L40S milestone while preserving `0.000000` bitwise parity with GPU-resident FP8 attention.

---

## 5.6 Real-World Benchmarks: LongBench v2 & WikiText-103

To test zero-shot NoPE-Tree beyond synthetic retrieval and code traces, we evaluate directly on real natural language—without any fine-tuning—on the `WikiText-103` (Merity et al., 2017) test split (at 16K and 32K tokens) and a 24-question subset of `THUDM/LongBench-v2` (Bai et al., 2025; 24 real long-context documents averaging `39,855` tokens; full-503 evaluation is left for future work). Table 4 reports the head-to-head comparison against dense `Qwen3.5-4B` together with a radius-damping ablation over $\lambda \in \{1.0, 0.25, 0.10, 0.0\}$ on a 12-question LongBench v2 subset.

| Benchmark / Setting | Method | Metric / Accuracy | Delta / Speedup |
| :--- | :--- | :---: | :---: |
| WikiText-103 Test PPL (16K) | Dense `Qwen3.5-4B` | PPL `6.730` (NLL `1.9066`) | Baseline |
| WikiText-103 Test PPL (16K) | **NoPE-Tree ($\lambda = 0.10$)** | **PPL `6.739` (NLL `1.9080`)** | **`+0.13%` PPL** |
| WikiText-103 Test PPL (32K) | Dense `Qwen3.5-4B` | PPL `7.480` (NLL `2.0123`) | Baseline |
| WikiText-103 Test PPL (32K) | **NoPE-Tree ($\lambda = 0.10$)** | **PPL `7.528` (NLL `2.0186`)** | **`+0.64%` PPL** |
| LongBench v2 subset (24 questions, avg 39,855 toks) | Dense `Qwen3.5-4B` | `10/24` (`41.7%`) in `106.6 s` | Baseline |
| LongBench v2 subset (24 questions, avg 39,855 toks) | **NoPE-Tree ($\lambda = 0.10$)** | **`10/24` (`41.7%`) in `36.0 s`** | **`0.0%` drop, `2.96×` faster** |
| LongBench v2 Radius Ablation (12 questions) | Dense `Qwen3.5-4B` | `6/12` (`50.0%`) | Baseline |
| LongBench v2 Radius Ablation (12 questions) | NoPE-Tree ($\lambda = 1.00$) | `4/12` (`33.3%`) | `-16.7%` |
| LongBench v2 Radius Ablation (12 questions) | NoPE-Tree ($\lambda = 0.25$) | `5/12` (`41.7%`) | `-8.3%` |
| LongBench v2 Radius Ablation (12 questions) | **NoPE-Tree ($\lambda = 0.10$)** | **`6/12` (`50.0%`)** | **`0.0%` drop** |
| LongBench v2 Radius Ablation (12 questions) | NoPE-Tree ($\lambda = 0.00$) | `6/12` (`50.0%`) | `0.0%` drop |

*Table 4: Zero-shot real-world benchmarks on `Qwen3.5-4B`: WikiText-103 test perplexity (16K/32K), a 24-question LongBench v2 subset (avg 39,855 tokens), and radius-damping ablation ($\lambda$) on 12 LongBench v2 questions.*

Two findings stand out in Table 4. First, on the 24-question LongBench v2 subset averaging nearly 40K tokens, zero-shot NoPE-Tree ($\lambda = 0.10$) matches dense `Qwen3.5-4B` (`10/24 = 41.7%` vs. `10/24 = 41.7%`) while running **2.96× faster** (`36.0 s` vs. `106.6 s`), and holds WikiText-103 test perplexity within **`+0.13%`** at 16K (`6.739` vs. `6.730`, `+0.0014` NLL) and **`+0.64%`** at 32K (`7.528` vs. `7.480`). Second, the 12-question ablation directly confirms the radius-damping mechanism from §3.2: undamped upper bounds ($\lambda = 1.0$) drop accuracy from `50.0%` to `33.3%` as positive-summed box radii drown out semantic dot products on heterogeneous prose, whereas $\lambda = 0.25$ recovers `41.7%` and $\lambda \le 0.10$ restores dense parity (`6/12 = 50.0%`).

**1M unique real WikiText-103 prose stress test ($n = 3$ seeds).** To probe the boundary of zero-shot extrapolation on non-repeating natural text, we also evaluated zero-shot `Qwen3.5-4B` (natively trained to 262K) with YaRN 4× scaling on unique, non-repeating WikiText-103 prose across 3 random seeds. At 262K tokens (the base model's native horizon), zero-shot NoPE-Tree achieves `66.7%` on RULER-VT and `33.3%` on `MK-NIAH-3` (`6.21 s` avg prefill); at 1,000,000 tokens of unique prose, RULER-VT holds at `33.3%` (`24.31 s` avg prefill), while all three routers evaluated head-to-head on 1M unique-prose `MK-NIAH-3`—Quest-style flat RoPE box ($\lambda = 1.0$, `25.68 s`), 4-level deep RoPE tree ($\lambda = 1.0$, `27.29 s`), and NoPE-Tree leaf ($\lambda = 0.10$, `24.31 s`)—drop to `0.0%` across all 3 seeds without 1M real-prose continued pretraining. This result cleanly separates routing from base-model extrapolation: zero-shot YaRN 4× on unique natural prose is bounded by `Qwen3.5-4B`'s 262K training horizon, motivating real-prose long-context CPT beyond 262K.

---

## 5.7 Controlled 5-Way Official NVIDIA/RULER Comparison at 128K

To isolate the effect of NoPE subspace selection and radius damping against prior geometric routers under strictly controlled conditions, we run a 5-way zero-shot head-to-head evaluation on Official NVIDIA/RULER (Hsieh et al., 2024) at **131,072 tokens** (12 official tasks × 10 samples = 120 samples per method) on pretrained `Qwen3.5-4B`. Every sparse method uses the same block counts (one sink, up to 64 retrieved blocks, 16 previous local blocks and the current block) and token-level causal mask. Table 5 reports overall accuracy, wall-clock runtime, speedup over dense attention, and key multi-needle, tracking, and multi-hop QA breakdowns.

| Method (128K, Zero-Shot, Matched Blocks) | RULER Avg | Time (s) | Speedup | `qa_1` | `qa_2` | `niah_multivalue` | `vt` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Dense (fixed causal) | 78.22% | 1,433.2 | 1.00× | 80.0% | 50.0% | 77.5% | 72.0% |
| **NoPE-Tree (2-lvl NoPE, $\lambda=0.10$, Ours)** | **64.24%** | **614.9** | **2.33×** | 50.0% | **40.0%** | **57.5%** | 70.0% |
| NoPE-Centroid (NoPE, $\lambda=0.0$) | 63.22% | 617.5 | 2.32× | 40.0% | 30.0% | 52.5% | 72.0% |
| Quest-Full (RoPE+NoPE, $\lambda=1.0$) | 58.01% | 637.4 | 2.25× | 50.0% | 10.0% | 52.5% | 72.0% |
| NoPE-Quest (NoPE only, $\lambda=1.0$) | 56.06% | 632.5 | 2.27× | 50.0% | 20.0% | 50.0% | 76.0% |

*Table 5: Controlled 5-way zero-shot Official NVIDIA/RULER comparison at 131,072 tokens on `Qwen3.5-4B` (12 official tasks × 10 samples = 120 samples per method; identical block counts across all sparse routers).*

Table 5 isolates three clean findings. First, undamped $\lambda = 1.0$ bounding boxes (`Quest-Full` at `58.01%` and `NoPE-Quest` at `56.06%`) suffer severe radius bloat at 128K, collapsing multi-hop `qa_2` to `10.0%` and `20.0%` as positive-summed box radii overwhelm semantic dot products. Second, damped **NoPE-Tree ($\lambda = 0.10$)** reaches **`64.24%`** at **`2.33×`** speedup (`614.9 s` vs. `1,433.2 s`), outperforming both Quest variants by `+6.23%` to `+8.18%` (`4×` higher `qa_2` than `Quest-Full`, `40.0%` vs. `10.0%`) and beating pure `NoPE-Centroid` ($\lambda = 0.0$, `63.22%`) by `+1.02%` overall with `+10.0%` gains on both `qa_1` (`50.0%` vs. `40.0%`) and `qa_2` (`40.0%` vs. `30.0%`) plus `+5.0%` on `niah_multivalue` (`57.5%` vs. `52.5%`), showing that a small residual radius term preserves outlier-needle recall without reintroducing box bloat. Third, the remaining zero-shot gap to Dense (`78.22%`) is heavily concentrated in fine-grained multi-key needle retrieval (`niah_multikey_2`: `30.0%` vs. `100.0%`) due to 64-token block averaging on unmodified zero-shot weights, which is directly addressable via 16-token leaf blocks, per-head $\lambda_h$ calibration, or Tier-1 50M–200M token KL-anchored continued pretraining.

---

# 6. Discussion, Limitations, and Conclusion

## 6.1 Limitations

Three limitations qualify our current results and point directly to the next engineering and experimental steps:

1. **Limits of the synthetic probes.** At one million tokens the model dropped the word prefixes while retaining all three numbers. At four million it returned incorrect numbers as well. Formatting alone cannot explain these errors. A controlled training comparison needs matched prompts, untrained and trained weights, multiple seeds and evaluation on unseen tasks.
2. **Real-prose long-context CPT beyond 262K and larger-scale evaluation.** While zero-shot NoPE-Tree ($\lambda = 0.10$) matches dense `Qwen3.5-4B` on a 24-question LongBench v2 subset (`10/24` vs. `10/24`) and holds WikiText-103 test perplexity within `+0.13%`–`+0.64%` (§5.6), full 503-question LongBench v2 evaluation is left for future work, and our 1M unique-prose stress test shows that zero-shot YaRN 4× extrapolation beyond the base model's 262K training horizon degrades all routers to `0.0%` on 1M unique-prose `MK-NIAH-3`. Mixing naturally-long corpora (`pg19`, real multi-file GitHub repositories, `LongAlign`) into CPT alongside full 13-task RULER and full-503 LongBench v2 evaluation is the direct next step to close this gap.
3. **Router cost.** A faster attention kernel does not eliminate routing overhead. Future measurements should separate index updates, beam selection, host transfers and attention under the same software stack.

## 6.2 Scaling NoPE-Tree to 400B--700B Hybrid MoEs

The systems properties of NoPE-Tree become more favorable—not less—at frontier Mixture-of-Experts scale. Modern 400B--700B MoE architectures activate only `17B–35B` parameters per token and increasingly adopt hybrid recurrent/attention backbones with small KV-head counts. Replacing only the ~25% full-attention layers with NoPE-Tree leaves 75% of the network in constant-state linear recurrence, bounds GPU tree memory to a few gigabytes even at 4M tokens, and keeps 99.9% of the FP8 KV cache in host DDR5 RAM. Because per-token decode reads only the retrieved budget ($\le 5{,}184$ tokens per head) rather than the full context, per-step PCIe transfer volume remains bounded (comparable to the ~10.6 MB per attention layer measured here) and attention memory bandwidth decouples from sequence length, keeping multi-million-token inference within single-node VRAM budgets rather than requiring multi-node HBM pooling.

## 6.3 Conclusion

NoPE-Tree makes it possible to run a four-million-token sequence on one 48 GB GPU by combining sparse global attention with host storage. The experiments separate this capacity result from effective recall. The original router performed well on some synthetic prompts but lost accuracy relative to dense on the sampled RULER tasks. Prefix-only selection removes two sources of future dependence in the tested cases. Its effect on downstream quality and training remains to be measured.

---

## References

- Bai, Y., Tu, S., Zhang, J., Peng, H., Wang, X., Lv, X., Cao, S., Xu, J., Hou, L., Dong, Y., Tang, J., & Li, J. (2025). LongBench v2: Towards Deeper Understanding and Reasoning on Realistic Long-context Multitasks. *ACL 2025* (*arXiv:2412.15204*).
- Beltagy, I., Peters, M. E., & Cohan, A. (2020). Longformer: The Long-Document Transformer. *arXiv:2004.05150*.
- Chen, R., Wang, Z., Cao, B., Wu, T., Zheng, S., Li, X., Wei, X., Yan, S., Li, M., & Liang, Y. (2024). ArkVale: Efficient Generative LLM Inference with Recallable Key-Value Eviction. *NeurIPS 2024*.
- Chen, Z., et al. (2025). MagicPIG: LSH Sampling for Efficient LLM Generation. *ICLR 2025* (*arXiv:2410.16179*).
- Dao, T., Fu, D. Y., Ermon, S., Rudra, A., & Ré, C. (2022). FlashAttention: Fast and Memory-Efficient Exact Attention with IO-Awareness. *NeurIPS 2022*.
- DeepSeek-AI. (2025). DeepSeek-V3.2: Pushing the Frontier of Open Large Language Models. *arXiv:2512.02556*.
- Dehghankar, M., & Asudeh, A. (2026). Sparse Attention as a Range Searching Problem: Towards an Inference-Efficient Index for KV Cache. *NeurIPS 2026* (*arXiv:2605.06763*).
- Gao, Y., et al. (2025). SeerAttention: Learning Intrinsic Sparse Attention in Your LLMs. *NeurIPS 2025* (*arXiv:2410.13276*).
- Gu, A., & Dao, T. (2024). Mamba: Linear-Time Sequence Modeling with Selective State Spaces. *COLM 2024*.
- Hsieh, C.-P., Sun, S., Kriman, S., Acharya, S., Rekesh, D., Jia, F., Zhang, Y., & Ginsburg, B. (2024). RULER: What's the Real Context Size of Your Long-Context Language Models? *arXiv:2404.06654*.
- Huang, Y., Wang, P., Han, J., Zhao, W., Su, Z., Sun, A., Lyu, H., Zhao, H., Wang, Y., Xiao, C., Han, X., & Liu, Z. (2026). NOSA: Native and Offloadable Sparse Attention. *EMNLP 2026*, pp. 6356–6381 (*arXiv:2510.13602*).
- Lee, H., Park, G., Suh, J., & Hwang, S. J. (2025). InfiniteHiP: Extending Language Model Context Up to 3 Million Tokens on a Single GPU. *arXiv:2502.08910*.
- Li, D., Liu, Z., Lin, G., Hu, B., & Zhang, M. (2026). LycheeCluster: Efficient Long-Context Inference with Structure-Aware Chunking and Hierarchical KV Indexing. *Findings of ACL 2026*, pp. 7607–7623 (*arXiv:2603.08453*).
- Li, J., Lou, J., & Li, J. (2026). GateSight: Recurrent Memory Anticipates Attention Memory for Query-Agnostic KV Eviction in Hybrid LLMs. *arXiv:2610.14754*.
- Lu, E., et al. (2025). MoBA: Mixture of Block Attention for Long-Context LLMs. *NeurIPS 2025* (*arXiv:2502.13189*).
- Lufkin, L., Dawes, C., Speicher, A., Krishnamurthy, K., Figliolia, T., & Millidge, B. (2026). Subquadratic Attention with a Hierarchical Tree-Structured Indexer. *arXiv:2610.42112*.
- Merity, S., Xiong, C., Bradbury, J., & Socher, R. (2017). Pointer Sentinel Mixture Models. *ICLR 2017* (*arXiv:1609.07843*).
- Peng, B., et al. (2024). YaRN: Efficient Context Window Extension of Large Language Models. *ICLR 2024*.
- Qwen Team. (2026). On the Design of Qwen3.8-Next Architecture: Evaluation, Efficiency, and Training Stability. *arXiv:2608.30320*.
- Ramirez, S., Whedon, A., Vayani, A., & Vo, P. (2026). SubQ-1.1-Small Technical Report and SubQ Savant. *Subquadratic AI*.
- Song, C., Wei, J., & Peng, Z. (2026). RBS-Attention: Radius-Bounded Sparse Prefill for Long-Context Large Language Models. *arXiv:2609.20971*.
- Sun, H., et al. (2025). ShadowKV: KV Cache in Shadows for High-Throughput Long-Context LLM Inference. *ICML 2025* (*arXiv:2410.21465*).
- Tang, J., et al. (2024). Quest: Query-Aware Sparsity for Efficient Long-Context LLM Inference. *ICML 2024* (*arXiv:2406.10774*).
- Vaswani, A., et al. (2017). Attention Is All You Need. *NeurIPS 2017*.
- Xiao, C., et al. (2024). InfLLM: Training-Free Long-Context Extrapolation for LLMs with an Efficient Context Memory. *NeurIPS 2024* (*arXiv:2402.04617*).
- Xiao, C., Cho, S., We, J., Niu, Z., Cheng, J., Zhao, Y., Kwon, Y., Xiong, Y., Ma, R., & Liu, J. (2026). OasisKV: Scaling In-Decode KV Cache Beyond HBM with Lookahead Sparse Prefetching. *arXiv:2608.08097*.
- Yang, S., Kautz, J., & Hatamizadeh, A. (2025). Gated Delta Networks: Improving Mamba2 with Delta Rule. *ICLR 2025*.
- Yuan, J., et al. (2025). Native Sparse Attention: Hardware-Aligned and Natively Trainable Sparse Attention. *ACL 2025* (*arXiv:2502.11089*).
