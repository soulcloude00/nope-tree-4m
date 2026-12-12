> Historical draft. See the [current manuscript](../paper.md) for the corrected method, measurements and conclusions.

## 3. Method: NoPE-Tree

NoPE-Tree turns a pretrained hybrid language model into a fully subquadratic long-context architecture without discarding its pretrained weights or compressing past tokens into a fixed-size state. The design rests on four pieces: targeted surgery on only the quadratic layers of a linear-attention hybrid (§3.1), exact axis-aligned bounding-box upper bounds computed via Tensor Core GEMMs (§3.2), restricting the routing index to position-invariant NoPE subspaces with a shallow 2-level tree (§3.3), and a unified single-softmax attention pass over the selected support (§3.4).

### 3.1 Hybrid Backbone Surgery

Most long-context sparse attention methods retrofit dense Transformers in which every layer maintains a full KV cache and pays $O(N^2)$ attention cost. We instead start from `Qwen3.5-4B` (4.21B total parameters, ~9.0 GB in BF16), a 32-layer hybrid backbone with an asymmetric layer layout:

- **24 linear recurrent layers (`GatedDeltaNet`):** These layers already run in $O(N)$ time with a constant $O(1)$ recurrent state regardless of sequence length. We leave all 24 layers completely untouched.
- **8 full gated-attention layers** at indices $\{3, 7, 11, 15, 19, 23, 27, 31\}$: These 8 layers—25% of the depth and 293.6M parameters (6.98% of the model)—are the *only* $O(N^2)$ compute and $O(N)$ KV-cache bottleneck in the network.

Each full-attention layer uses Grouped-Query Attention (GQA) with $H_q = 16$ query heads, $H_{kv} = 4$ key-value heads (group size $G = H_q / H_{kv} = 4$), head dimension $D = 256$, per-head RMSNorm on queries and keys (`q_norm`, `k_norm`), and a learned output sigmoid gate applied before the output projection:
$$y = W_O \big(\text{Attn}(Q, K, V) \odot \sigma(g)\big)$$
In plain English, the attention output for each token is multiplied elementwise by a sigmoid gate $g$ produced alongside the queries before passing through $W_O$.

Two properties of this backbone make it unusually well suited for ultra-long contexts:

1. **4.5× smaller KV cache than a pure Transformer.** Only 8 layers store KV states, with $4 \times 256$ elements per token per layer (16,384 K+V scalars per token across the entire model). At $L = 4{,}000{,}000$ tokens, the full KV cache occupies 131.1 GB in BF16, **65.5 GB in FP8 (`float8_e4m3fn`)**, or 32.8 GB in INT4—a 4.5× reduction compared to a 36-layer pure Transformer with the same per-layer KV width.
2. **75% position-invariant head dimensions.** `Qwen3.5-4B` applies Partial RoPE (`partial_rotary_factor = 0.25`, native context 262,144 with $\theta = 10^7$): only dimensions $[0{:}64]$ ($D_{\text{RoPE}} = 64$) receive rotary position embeddings, while dimensions $[64{:}256]$ ($D_{\text{NoPE}} = 192$) are pure NoPE (No Positional Encoding).

Replacing only these 8 full-attention layers with NoPE-Tree—while sharing the exact pretrained `q_proj`, `k_proj`, `v_proj`, `o_proj`, `q_norm`, and `k_norm` weights—makes the entire model 100% subquadratic end-to-end and preserves exact checkpoint compatibility with the base model.

### 3.2 Exact Bounding-Box Upper Bounds via Tensor Cores

To retrieve relevant keys from millions of tokens without scoring every token individually, we organize the key cache into a causal hierarchy of axis-aligned bounding boxes.

Given keys $K \in \mathbb{R}^{B \times H_{kv} \times L_k \times D}$, we partition the sequence into contiguous leaf blocks of $B_{\text{blk}} = 64$ tokens, yielding $N_{\text{leaf}} = \lceil L_k / B_{\text{blk}} \rceil$ leaf blocks. If the final block is incomplete, we pad it by repeating the last valid key so zero padding never distorts the block bounds. For each block $b$, we record the elementwise minimum and maximum across its tokens and reparameterize the box into its midpoint and non-negative half-width (radius):
$$k^{\text{mid}}_b = \frac{k^{\max}_b + k^{\min}_b}{2}, \qquad k^{\text{rad}}_b = \frac{k^{\max}_b - k^{\min}_b}{2} \ge 0$$
Here $k^{\text{mid}}_b$ is the geometric center of the key block along each coordinate, and $k^{\text{rad}}_b$ is how far any key in the block can deviate from that center.

Now consider scoring a query vector $q$ against block $b$. For any single coordinate $d$, the maximum possible contribution of a key $k \in [k^{\min}_b, k^{\max}_b]$ satisfies the exact algebraic identity:
$$\max\big(q_d k^{\min}_{b,d},\; q_d k^{\max}_{b,d}\big) = q_d k^{\text{mid}}_{b,d} + |q_d|\, k^{\text{rad}}_{b,d}$$
The intuition is simple: when $q_d \ge 0$, the product is maximized at the upper wall $k^{\max}_{b,d} = k^{\text{mid}}_{b,d} + k^{\text{rad}}_{b,d}$; when $q_d < 0$, it is maximized at the lower wall $k^{\min}_{b,d} = k^{\text{mid}}_{b,d} - k^{\text{rad}}_{b,d}$, and since $-q_d = |q_d|$, both branches collapse to the same expression. Summing over coordinates $d$ gives the tightest axis-aligned upper bound on any token's dot product inside block $b$:
$$\max_{k \in b}\; q \cdot k \;\le\; \begin{bmatrix} q & |q| \end{bmatrix} \begin{bmatrix} k^{\text{mid}}_b \\ k^{\text{rad}}_b \end{bmatrix}$$
In plain English, concatenating $q$ with its elementwise absolute value $|q|$ and concatenating $k^{\text{mid}}_b$ with $k^{\text{rad}}_b$ turns exact bounding-box upper-bound scoring into a **single matrix multiplication** in $\mathbb{R}^{2D_r}$ (where $D_r$ is the routing dimension). Rather than running custom branching kernels over `min`/`max` tables, every level of our router runs directly as a batched GEMM on GPU Tensor Cores.

**Query tiling and GQA max-pooling.** During prefill, we group queries into tiles of $B_q = 32$ tokens (for single-token decode, $L_q = 1$ gives a single tile). Each tile forms one augmented representative query $\tilde{q} = [\bar{q},\; \hat{q}_{\text{abs}}] \in \mathbb{R}^{2D_r}$, where $\bar{q}$ is the mean query vector across the tile and $\hat{q}_{\text{abs}} = \max_{t \in \text{tile}} |q_t|$ is the elementwise maximum magnitude. Because $G = 4$ query heads share each KV head, we score all $G$ heads against the candidate boxes and take the maximum across the group:
$$S(t, h_{kv}, b) = \max_{g \in \{1,\dots,G\}} \tilde{q}_{t, h_{kv}, g} \cdot \begin{bmatrix} k^{\text{mid}}_{h_{kv}, b} \\ k^{\text{rad}}_{h_{kv}, b} \end{bmatrix}$$
Taking the `max` across the $G = 4$ GQA heads guarantees that if *any* query head in the group strongly matches a distant key block, that block is selected for the entire group. All 4 query heads then share one block-index list and load each selected KV block from memory only once.

**Hierarchical tree construction and causal beam search.** Upper tree levels are built bottom-up with branching factor $b_f = 16$: each parent node takes the elementwise `min` of its 16 children's $k^{\min}$ and `max` of their $k^{\max}$, then converts to $(k^{\text{mid}}, k^{\text{rad}})$. Because `min` and `max` are associative, every ancestor box encloses all keys in its subtree, so the upper-bound guarantee holds at every level. During routing, a top-down beam search starts at the root level, masks out any node outside the valid causal distant region, keeps the top `beam_width` ($= 16$) nodes, expands their $16 \times 16 = 256$ children, and repeats down to the leaf level where it selects the top-$K$ blocks. Query tiles are routed in chunks (`route_tile_chunk = 1024`) so routing workspace memory stays $O(1)$ regardless of sequence length.

### 3.3 Why Position Blinds the Index

A straightforward bounding-box tree over all $D = 256$ key dimensions fails completely at 4,000,000 tokens (0/3 zero-shot multi-needle recall). Diagnosing this failure revealed two distinct geometric causes—both of which are easy to see once you picture what a bounding box encloses.

**1. RoPE phase rotation bloats bounding boxes.** Rotary Position Embeddings rotate each 2D coordinate pair $(k_{2j}, k_{2j+1})$ at token position $m$ by angle $m\theta_j$. Over a multi-block span of hundreds or thousands of tokens, the angle $m\theta_j$ sweeps through full periods, so $\cos(m\theta_j)$ and $\sin(m\theta_j)$ oscillate across $[-1, +1]$. Even if a key block holds semantically coherent tokens, their rotated coordinates span both positive and negative extremes:
$$k^{\min}_{b,d} \approx -\|k^{(j)}\|_2, \qquad k^{\max}_{b,d} \approx +\|k^{(j)}\|_2 \quad \Longrightarrow \quad k^{\text{mid}}_{b,d} \approx 0,\;\; k^{\text{rad}}_{b,d} \approx \|k^{(j)}\|_2$$
In plain English, RoPE pushes the box center toward zero and inflates the box radius to the full vector norm for every block in the sequence. The upper bound $q \cdot k^{\text{mid}} + |q| \cdot k^{\text{rad}}$ degenerates into a content-blind norm check $|q| \cdot k^{\text{rad}}$ that assigns nearly identical scores to every distant block.

Restricting routing strictly to the **192 position-invariant NoPE dimensions (`[64:256]`)** eliminates positional rotation from the index. Because NoPE coordinates never rotate with sequence position, semantically related keys stay clustered across millions of tokens, keeping $k^{\text{rad}}$ small and upper-bound scores discriminative. (Full 256-dim keys, including the 64 RoPE dimensions, are still used unchanged during the attention dot product itself; only the tree index operates on the 192-dim NoPE subspace.)

**2. Deep coarsening merges too many tokens into one box.** Even inside the NoPE subspace, building a deep tree all the way down to a handful of root nodes destroys selectivity. At $4{,}000{,}000$ tokens ($62{,}500$ leaf blocks of 64 tokens):

- **4-level tree (`min_root_nodes = 64`):** Coarsening with branching factor 16 merges $16^3 = 4{,}096$ leaf blocks—**262,144 tokens**—into every root node. A single axis-aligned box enclosing a quarter-million diverse tokens stretches across the entire key distribution, causing zero-shot 4M multi-needle recall to collapse to **0/3 (0%)** even when restricted to NoPE dimensions.
- **Shallow 2-level tree (`min_root_nodes = 4096`):** Stopping tree coarsening as soon as a level has at most `min_root_nodes = 4096` nodes produces a 2-level hierarchy at 4M tokens: $62{,}500$ leaf blocks (64 tokens each) grouped under $\lceil 62{,}500 / 16 \rceil = 3{,}907$ Level-1 parent nodes. **No internal node ever spans more than $16 \times 64 = 1{,}024$ tokens**—a **256× tighter** span per node.

Because Tensor Cores score $3{,}907$ Level-1 nodes plus $16 \times 16 = 256$ leaf candidates in **under 0.1 ms** on a modern GPU, stopping coarsening at `min_root_nodes = 4096` adds virtually zero latency while raising zero-shot 4,000,000-token multi-needle recall from **0/3 to 3/3 (100%)**.

### 3.4 Unified Single-Softmax Attention

For each query tile $t$ (covering $B_q = 32$ tokens), the router assembles the disjoint union of three key-block sets, sorted in ascending block order:
$$\mathcal{B}(t) = \underbrace{\mathcal{B}_{\text{sink}}}_{1 \times 64 = 64\text{ toks}} \;\cup\; \underbrace{\mathcal{B}_{\text{top-}K}(t)}_{K \times 64\text{ toks}} \;\cup\; \underbrace{\mathcal{B}_{\text{local}}(t)}_{16 \times 64 = 1{,}024\text{ toks}}$$
In plain English, every query always sees the first 64 attention-sink tokens (when outside the local window), the most recent 1,024 local tokens (plus its own causal block), and up to $K$ distant blocks retrieved from the middle region $[\text{sink\_blocks},\; \text{local\_start\_blk})$ by the NoPE-Tree router. By construction, the three intervals are strictly non-overlapping, so no token is ever double-counted.

With $K = 64$ retrieved blocks (our 4M evaluation budget; $K = 32$ during 128K training), each query attends to at most $64 + 4{,}096 + 1{,}024 = 5{,}184$ tokens—just **0.10–0.13%** of a 4,000,000-token context. NoPE-Tree computes a **single exact softmax** over all tokens in $\mathcal{B}(t)$ with exact token-level causal masking ($n \le m$), rather than combining separate local and global attention branches with learned interpolation gates:
$$\text{Attn}(q_m) = \sum_{n \in \mathcal{T}(t),\, n \le m} \frac{\exp(q_m \cdot k_n / \sqrt{D})}{\sum_{j \in \mathcal{T}(t),\, j \le m} \exp(q_m \cdot k_j / \sqrt{D})}\, v_n$$
where $\mathcal{T}(t)$ denotes all token positions belonging to blocks in $\mathcal{B}(t)$.

This unified softmax delivers two properties simultaneously:
1. **Zero softmax dilution:** Dense attention at 4M tokens spreads probability mass across four million distractor keys, drowning out sharp needles. Restricting the softmax denominator to $\le 5{,}184$ relevant and local tokens keeps attention weights crisp at any sequence length.
2. **Zero-shot drop-in equivalence with dense attention:** On the selected support, the normalization and value weighting are mathematically identical to standard FlashAttention. Pretrained weights therefore work immediately without retraining, and whenever the sequence length $L_k$ is no larger than the sparse budget, NoPE-Tree falls back directly to exact dense SDPA.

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

Even with a 4.5× smaller hybrid KV cache and FP8 quantization, a 4,000,000-token KV cache still requires **65.5 GB**—too large to fit alongside model weights on a 48 GB L40S or leave meaningful batch headroom on an 80 GB H100.

NoPE-Tree breaks this HBM wall by splitting the KV cache across host DDR5 RAM and GPU HBM according to access frequency:

1. **Cold FP8 KV blocks in pinned host RAM (0 GB GPU VRAM):** All $65.5\text{ GB}$ of FP8 K and V blocks reside in pinned host DDR5 RAM in a block-major layout `[H_kv, max_blocks, 64, 256]`, so every 64-token block is contiguous in host memory for fast DMA.
2. **Tiny 2-level bounding-box tree on GPU (~2.0 GB GPU VRAM):** Only the BF16 leaf bounds (`leaf_min`, `leaf_max`) and Level-1 parent boxes live on GPU—roughly 2.0 GB across all 8 layers at 4M tokens (a ~30× reduction in GPU KV residency relative to the 65.5 GB FP8 cache).
3. **Deduplicated block staging & dual-indexed Triton kernel:** On each prefill chunk or decode step:
   - New BF16 K/V tokens are quantized to FP8 on GPU (halving PCIe write traffic), written into their block-major slots in pinned host RAM, and used to update the GPU leaf bounds in place. During decode, the upper tree is cached and rebuilt only when a new 64-token block starts.
   - The GPU-resident 2-level tree routes every query tile to its selected logical block IDs (`OrigIdx`).
   - For each KV head $h \in \{0, \dots, 3\}$, we deduplicate the selected logical block IDs across all query tiles in the step (`u_h = unique(OrigIdx[h])`), remap each logical ID to a compact scratchpad slot via binary search (`StageIdx = searchsorted(u_h, OrigIdx[h])`), and copy *only* those $U_h$ unique FP8 blocks from pinned host RAM into a tiny GPU scratchpad `[1, H_kv, U_max, 64, 256]`.
   - Finally, the staged Triton kernel runs block-sparse FlashAttention using **dual indexing**: `StageIdx` addresses the physical slot inside the GPU scratchpad (`KStage`, `VStage`), while `OrigIdx` supplies the true logical sequence position (`o_blk * 64 + offs_n`) for exact causal masking and sequence-length bounds.

**Bitwise parity & DMA correctness.** During implementation, issuing `copy_(k_cpu[h, u_cpu], non_blocking=True)` triggered a subtle host use-after-free because Python freed the temporary gathered CPU tensor before asynchronous PCIe DMA completed. Making the staged copy synchronous (or using pre-allocated pinned staging buffers) fixed the hazard and achieved **`0.000000` bitwise maximum difference** against GPU-resident FP8 KV across both chunked prefill and autoregressive decode on an L40S.

**Why dense attention cannot do this—and the resulting economics.** Dense attention must read 100% of the 65.5 GB KV cache on every decode token; over a 32–64 GB/s PCIe link, streaming the full cache takes over a second per token, making CPU offload impractical. NoPE-Tree reads only $\sim 0.1\%$ of KV blocks per step ($\le 5{,}184$ tokens $\approx 85\text{ MB}$ across all 8 layers at 4M), turning PCIe transfer into a minor overhead. On a single 48 GB NVIDIA L40S, peak GPU VRAM at 3M–4M tokens drops from **83.0 GB** (GPU-resident FP8 KV) to **14.6–15.2 GB** (leaving 33 GB of VRAM free). Moving 4M-token inference from multi-GPU H100/H200 nodes onto a single commodity 48 GB GPU brings 4M-context serving economics down to roughly **$0.02–$0.10 per 1M tokens**.

### 4.3 Memory-Efficient Training Backward

For continued pretraining up to 128K tokens, we freeze the 24 Gated DeltaNet layers and all MLPs, updating only the 8 NoPE-Tree attention layers (293.61M / 4,205.8M = 6.98% of parameters). Routing indices are computed under `no_grad()` so block selection acts as a discrete hard-attention support while full gradients flow through `Q`, `K`, and `V` on every selected block.

A naive PyTorch block-sparse backward that materializes float32 `[T, G, B_q, M * B_blk]` attention logits and probabilities runs out of HBM well before 64K tokens. We avoid this by processing query tiles in chunks of `tile_chunk = 32` (1,024 query tokens per chunk):

1. **Block gather + fused SDPA:** For each 32-tile chunk, we gather only the selected K and V blocks into `[B, H_kv, T, M_max * 64, D]`, build the exact boolean causal mask (ensuring any padded query row has at least one unmasked entry and zeroing its output afterward to prevent NaN gradients), and call PyTorch's fused `scaled_dot_product_attention`. No float32 attention matrix is ever materialized in HBM.
2. **Per-chunk non-reentrant gradient checkpointing:** Whenever `N_q_tiles > 32`, each 32-tile chunk is wrapped in `torch.utils.checkpoint.checkpoint(..., use_reentrant=False)`, recomputing the chunk's gathered K/V tensors on the fly during backward.

This keeps backward activation memory $O(1)$ in sequence length, enabling full-sequence **64K and 128K** training on a **single H200 GPU** without out-of-memory failures.
