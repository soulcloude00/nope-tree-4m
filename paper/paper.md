# Position Blinds the Index: Four-Million-Token Sparse Attention on a Single 48 GB GPU

**Haresh K** — Forge (`haresh@forge.inc`)

## Abstract

Dense attention requires quadratic computation during prefill. Moving the key and value cache to host memory also makes the cost of retrieving distant tokens important. We study how to choose a small set of pages on a hybrid model with partial rotary embeddings.

We introduce NoPE-Tree, a sparse attention method for hybrid models with partial rotary embeddings. It ranks pages using the coordinates that receive no rotation and scores selected tokens in the full head space. We identify two sources of future information in tiled routing and evaluate a prefix-only correction. On two repeated-background prompts of four million tokens each, all 32 layers of Qwen3.5-4B took a mean of 35.42 s to prefill with sparse attention and 1,639.01 s with dense attention on the same three H200s using BF16 caches. Both methods recovered both ordered answers. A separate FP8 host-offload run used 15.24 GB of GPU memory on one L40S. Quality depended on the task. On a fresh 130-example RULER sample at 128K, a larger local window reached 90.94% versus 95.38% for dense, with a $2.29\times$ prefill speedup. On nine four-million-token probes in varied prose, a full-history read at the end of a sparse prefill produced only one exact answer. These results establish a reduction in processing time on the tested inputs and expose a gap between context capacity and reliable use of distant evidence.

---

## 1. Introduction

Long documents make two different demands on a model. The system must fit the prompt and finish prefill in time, and the model must use evidence at the required positions. For dense causal attention, the number of query--key pairs grows quadratically. Even with just eight global layers, the Qwen3.5-4B KV cache at four million tokens needs 131.1 GB in BF16 or 65.5 GB in FP8. Neither fits entirely on a 48 GB GPU. Moving the cache to host memory makes the bytes read per step important.

A content index can reduce the number of keys read. We store the coordinate-wise extrema of blocks and route each query tile to a bounded set of blocks. The softmax operates on the resulting support. A smaller support can remove distractors, but missing relevant keys changes the result. We measure efficiency and answer quality separately.

In a zero-shot experiment over four million tokens, two configurations indexing rotary and unrotated features together failed to recover any of three bindings. We investigate two possible sources of error. Rotation can widen coordinate ranges, and aggregating many leaves into a parent can make the resulting box less selective. The ablation tests a particular model and prompt.

Qwen3.5-4B applies rotary embeddings to 64 of the 256 coordinates per global attention head. Our router uses the remaining 192 coordinates to score pages. They avoid direct rotation, although upstream layers can still encode position. At four million tokens, the selected two-level tree groups 16 pages of 64 tokens under each parent, giving a parent span of 1,024 tokens. The same implementation uses a flat index when all pages fit under the root cap.

Each aligned tile covers one sink, up to 64 remote blocks, 16 preceding local blocks and part of the current block. At most 5,248 tokens participate per row. The original router recovered three bindings in one four-million-token prompt and matched the dense count of 10 correct answers on a 24-question LongBench v2 subset. At 128K it trailed dense by 13.98 percentage points on 12 RULER tasks. These experiments used a tiled representative that could depend on later queries. We separate those results from new prefix-only evaluations.

We study three aspects of long-context inference.

1. **Routing in the invariant subspace.** We compare two tree depths and two sets of coordinates. Only the shallow NoPE configuration recovered all three pairs in the tested four-million-token prompt. We also show how to prevent future inputs from affecting the selected pages.
2. **Staged attention training.** We update the eight attention layers and assess the resulting model on synthetic prompts up to four million tokens. We report both successes and failures, including incorrect associations between retrieved keys and values.
3. **Memory and latency.** We distinguish a host-offloaded deployment using 15.24 GB of GPU memory at four million tokens on one L40S from paired, GPU-resident experiments comparing the entire model with dense attention.

---

## 2. Related Work

### 2.1 Long positions and access to the past

Position interpolation and approaches such as YaRN (Peng et al., 2024) change how a model represents distant tokens. Local attention and hybrids that interleave local and global layers (Beltagy et al., 2020 and Meta, 2025) limit the number of layers or positions with full attention. Each remaining dense global layer still requires quadratic prefill work. Mamba, RWKV and Gated DeltaNet (Gu and Dao, 2024, Peng et al., 2023 and Yang et al., 2025) carry a bounded recurrent state. In our Qwen experiments we leave the 24 recurrent layers in place and modify the other eight layers.

### 2.2 Inference-time retrieval and offload

Quest (Tang et al., 2024) scores pages using key extrema. ArkVale and OasisKV (Chen et al., 2024 and Xiao et al., 2026) study page selection with offloaded memory. InfLLM, InfiniteHiP, ShadowKV and MagicPIG (Xiao et al., 2024, Lee et al., 2025, Sun et al., 2025 and Chen et al., 2025) explore representative keys, hierarchical pruning, low-rank key storage or hashing. We study how the coordinates included in a page summary affect retrieval, and how to choose pages during prefill without consulting future tokens. A host-resident archive also incurs a transfer cost that depends on the union of pages requested by each chunk.

### 2.3 Sparse attention and learned routing

Native Sparse Attention, DeepSeek Sparse Attention, MoBA, SeerAttention and NOSA (Yuan et al., 2025, DeepSeek-AI, 2025, Lu et al., 2025, Gao et al., 2025 and Huang et al., 2026) explore different ways of selecting or combining sparse attention blocks. We reuse the original query and key projections. The router can operate without training, and its choices can still miss the most relevant pages. We evaluate updates to the attention weights separately.

### 2.4 Geometric and hybrid approaches

Related work studies radius-based selection, hierarchical clustering and range searching (Song et al., 2026, Li et al., 2026 and Dehghankar and Asudeh, 2026). Tree-structured indexing, hybrid architecture design and eviction policies also motivate comparisons across systems (Lufkin et al., 2026, Qiu et al., 2026 and Li et al., 2026). Our four-million-token ablation covers two tree depths and two choices of dimensions on one input. The best setting in that experiment may change with the model and data.

The SubQ-1.1-Small technical report (Ramirez et al., 2026) gives a 13-task RULER average of 99.12% at 128K. A separate SubQ Savant release (Subquadratic AI, 2026) reports a time to first token of 45 seconds at four million tokens. These are results for different models. A direct comparison would require the same prompt set, generation protocol, timing boundaries and hardware.

---

## 3. Method: NoPE-Tree

NoPE-Tree replaces global attention in a pretrained hybrid model. The bounded search and the cost of maintaining the index are analyzed separately.

### 3.1 Replacing global attention in the hybrid model

We use [Qwen3.5-4B](https://huggingface.co/Qwen/Qwen3.5-4B) (4.21B total parameters, ~9.0 GB in BF16), a 32-layer hybrid backbone with an asymmetric layer layout:

- **24 linear recurrent layers (`GatedDeltaNet`):** These layers already run in $O(N)$ time with a constant $O(1)$ recurrent state regardless of sequence length. We leave all 24 layers completely untouched.
- **8 full gated-attention layers** at indices $\{3, 7, 11, 15, 19, 23, 27, 31\}$: These 8 layers—25% of the depth and 293.6M parameters (6.98% of the model)—are the *only* $O(N^2)$ compute and $O(N)$ KV-cache bottleneck in the network.

Each full-attention layer uses Grouped-Query Attention (GQA) with $H_q = 16$ query heads, $H_{kv} = 4$ key-value heads (group size $G = H_q / H_{kv} = 4$), head dimension $D = 256$, per-head RMSNorm on queries and keys (`q_norm`, `k_norm`), and a learned output sigmoid gate applied before the output projection:
$$y = W_O \big(\text{Attn}(Q, K, V) \odot \sigma(g)\big),$$
where the attention output for each token is modulated elementwise by a sigmoid gate $g$ produced alongside the queries before passing through $W_O$.

Two properties of this backbone make it unusually well suited for ultra-long contexts:

1. **4× smaller KV cache than a pure Transformer.** Only 8 of the 32 layers store KV states, with $4 \times 256$ elements per token per layer (16,384 K+V scalars per token across the entire model). At $L = 4{,}000{,}000$ tokens, the full KV cache occupies 131.1 GB in BF16, **65.5 GB in FP8 (`float8_e4m3fn`)**, or 32.8 GB in INT4—a 4× reduction compared to a 32-layer pure Transformer with the same per-layer KV width.
2. **75% of head dimensions have no direct rotation.** `Qwen3.5-4B` applies Partial RoPE (`partial_rotary_factor = 0.25`, native context 262,144 with $\theta = 10^7$): only dimensions $[0{:}64]$ ($D_{\text{RoPE}} = 64$) receive rotary position embeddings, while dimensions $[64{:}256]$ ($D_{\text{NoPE}} = 192$) do not receive a rotation. Earlier layers can still encode position.

The replacement reuses the pretrained query, key, value, output and normalization weights. The end-to-end cost also depends on index maintenance, the number of full-history query rows and the number of tokens generated. We account for these separately.

### 3.2 Exact Bounding-Box Upper Bounds via Tensor Cores

To retrieve relevant keys from millions of tokens without scoring every token individually, we organize the key cache into a causal hierarchy of axis-aligned bounding boxes.

Given keys $K \in \mathbb{R}^{B \times H_{kv} \times L_k \times D}$, we partition the sequence into contiguous leaf blocks of $B_{\text{blk}} = 64$ tokens, yielding $N_{\text{leaf}} = \lceil L_k / B_{\text{blk}} \rceil$ leaf blocks. If the final block is incomplete, we pad it by repeating the last valid key so zero padding never distorts the block bounds. For each block $b$, we record the elementwise minimum and maximum across its tokens and reparameterize the box into its midpoint and non-negative half-width (radius):
$$k^{\text{mid}}_b = \frac{k^{\max}_b + k^{\min}_b}{2}, \qquad k^{\text{rad}}_b = \frac{k^{\max}_b - k^{\min}_b}{2} \ge 0$$
Here $k^{\text{mid}}_b$ is the geometric center of the key block along each coordinate, and $k^{\text{rad}}_b$ is how far any key in the block can deviate from that center.

Now consider scoring a query vector $q$ against block $b$. For any single coordinate $d$, the maximum possible contribution of a key $k \in [k^{\min}_b, k^{\max}_b]$ satisfies the exact algebraic identity:
$$\max\big(q_d k^{\min}_{b,d},\; q_d k^{\max}_{b,d}\big) = q_d k^{\text{mid}}_{b,d} + |q_d|\, k^{\text{rad}}_{b,d}$$
When $q_d \ge 0$, the product is maximized at the upper endpoint $k^{\max}_{b,d} = k^{\text{mid}}_{b,d} + k^{\text{rad}}_{b,d}$; when $q_d < 0$, it is maximized at the lower endpoint $k^{\min}_{b,d} = k^{\text{mid}}_{b,d} - k^{\text{rad}}_{b,d}$, and since $-q_d = |q_d|$, both branches collapse to the same expression. Summing over coordinates $d$ gives the tightest axis-aligned upper bound on any token's dot product inside block $b$:
$$\max_{k \in b}\; q \cdot k \;\le\; \begin{bmatrix} q & |q| \end{bmatrix} \begin{bmatrix} k^{\text{mid}}_b \\ k^{\text{rad}}_b \end{bmatrix}$$
Concatenating $q$ with its elementwise absolute value $|q|$ and concatenating $k^{\text{mid}}_b$ with $k^{\text{rad}}_b$ thus casts exact bounding-box upper-bound scoring as a **single matrix multiplication** in $\mathbb{R}^{2D_r}$ (where $D_r$ is the routing dimension). Rather than running custom branching kernels over `min`/`max` tables, every level of our router executes directly as a batched GEMM on GPU Tensor Cores.

**Radius damping for diverse natural prose.** In practice, we introduce a scalar radius-damping coefficient $\lambda \in [0, 1]$ into the block score:
$$\text{score}(q, b) = q \cdot k^{\text{mid}}_b + \lambda\, |q| \cdot k^{\text{rad}}_b = \begin{bmatrix} q & \lambda |q| \end{bmatrix} \begin{bmatrix} k^{\text{mid}}_b \\ k^{\text{rad}}_b \end{bmatrix}$$
For $\lambda<1$ the score is a heuristic. For example, $q=1$ and a block containing $-1$ and $1$ give a maximum of $1$ and a score of $\lambda$. The damped score uses the same single Tensor Core GEMM while controlling the trade-off between worst-case envelope coverage ($\lambda = 1.0$) and midpoint semantic alignment ($\lambda = 0.0$). On diverse real prose, every coordinate of $|q| \cdot k^{\text{rad}}_b$ is non-negative, so at $\lambda = 1.0$ the positive-summed radii of high-variance blocks can dominate the signed semantic dot product $q \cdot k^{\text{mid}}_b$. Damping the radius term to $\lambda = 0.10$ suppresses box-width bias and matches the dense answer count on our LongBench subset (§5.6)—consistent with the radius-weighted bounding-box scoring formulations in RBS-Attention (Song et al., 2026) and OasisKV (Xiao et al., 2026), the latter of which also pairs radius-weighted scoring with host-memory KV offloading.

**Query tiling and GQA max-pooling.** In the historical implementation, we group prefill queries into tiles of $B_q = 32$ tokens (for single-token decode, $L_q = 1$ gives a single tile). Each tile forms one augmented representative query $\tilde{q} = [\bar{q},\; \lambda \hat{q}_{\text{abs}}] \in \mathbb{R}^{2D_r}$, where $\bar{q}$ is the mean query vector across the tile and $\hat{q}_{\text{abs}} = \max_{t \in \text{tile}} |q_t|$ is the elementwise maximum magnitude. Because $G = 4$ query heads share each KV head, we score all $G$ heads against the candidate boxes and take the maximum across the group:
$$S(t, h_{kv}, b) = \max_{g \in \{1,\dots,G\}} \tilde{q}_{t, h_{kv}, g} \cdot \begin{bmatrix} k^{\text{mid}}_{h_{kv}, b} \\ k^{\text{rad}}_{h_{kv}, b} \end{bmatrix}$$
The group maximum lets each query head nominate candidates. A finite beam can still prune a strong match. The four heads share the final block list.

**Hierarchical tree construction and beam search.** Upper tree levels are built bottom-up with branching factor $b_f = 16$: each parent node takes the elementwise `min` of its 16 children's $k^{\min}$ and `max` of their $k^{\max}$, then converts to $(k^{\text{mid}}, k^{\text{rad}})$. Because `min` and `max` are associative, every ancestor box encloses all keys in its subtree, so the undamped inequality applies at every level for a fixed query in the indexed coordinates. During routing, a top-down beam search starts at the root level, discards nodes disjoint from the distant region, keeps the top `beam_width` (64 in the 4M evaluation) nodes, expands their children, and repeats down to the leaf level where it selects the top-$K$ blocks. Processing a fixed number of tiles at a time bounds the transient score matrix at each level. The full set of routing decisions and the persistent index still scale with sequence length.

**Prefix-only routing.** The original experiments use a tile mean and maximum magnitude. Later queries can therefore change the support of an earlier row, even when the final softmax masks every future token. An ancestor intersecting the distant region can also include future keys. Our `strict_causal` mode uses the first query of the tile and scores only nodes ending at or before the distant cutoff. At each level we also expand the one parent crossing the cutoff, admitting only its complete children. This adds at most $b_f$ candidates per descent. The first query may be less representative of later rows. The historical runs use the original rule. Sections 5.8 through 5.11 use prefix-only selection.

To see why this suffices for a fixed tile layout, let $a$ be the tile start and $c$ the first local page. Every eligible root is a function only of keys before $c$, hence before $a$. At each descent the same is true for every child considered for selection. The crossing parent is located by its index alone. Induction over levels therefore makes the remote set a function of the prefix through $a$ under a fixed tie rule. The position mask removes later local keys for each row. This argument concerns changes to future token values at fixed length. Changing the chunking can alter the tile representative and the result.

### 3.3 Why Position Blinds the Index

**Rotation and coordinate range.** Consider a pair of coordinates of fixed norm $r$ and initial angle $\phi$. After rotation by $m\theta$, its first coordinate is $r\cos(\phi+m\theta)$. For a block of $B$ consecutive positions with identical unrotated keys, the range of this coordinate is bounded by
$$\max_{i,j < B}|r\cos(\phi+i\theta)-r\cos(\phi+j\theta)|\leq r\,\min(2,(B-1)|\theta|).$$
The bound follows both from the diameter of the circle and from the Lipschitz constant of cosine. A block sampling phases near both extrema can have radius close to $r$. Low-frequency pairs can remain narrow. Real keys also vary in content, so rotation alone does not determine the range. Restricting the index to 192 unrotated coordinates removes explicit rotation there. The corresponding hidden states can still encode position. Attention on selected keys uses all 256 coordinates.

**Tree depth.** Every parent encloses its children, so for a fixed query its undamped box bound cannot decrease under merging. At four million tokens, 62,500 leaves of 64 tokens each give 3,907 parents at fanout 16. A root cap of 4,096 stops there, with a maximum span of 1,024 tokens. A cap of 64 produces two additional levels, with a maximum span of 262,144 tokens. The final group may be incomplete. The smaller cap reduces root work and increases the span represented by each candidate. Which configuration retrieves better is an empirical question.

At four million tokens the root scan scores 3,907 boxes. The 64-parent evaluation beam visits up to $64\times16=1{,}024$ children. Strict mode can add up to 16 boundary candidates. With a fixed root cap, beam and branch factor, the number of levels grows logarithmically. Routing therefore costs at most $O(N\log N)$ over a sequence of length $N$ for fixed dimensions and tile size. The root scan grows with length until the cap is reached.

### 3.4 Unified Single-Softmax Attention

For each query tile $t$ (covering $B_q = 32$ tokens), the router assembles the disjoint union of three key-block sets, sorted in ascending block order:
$$\mathcal{B}(t) = \underbrace{\mathcal{B}_{\text{sink}}}_{1 \times 64 = 64\text{ toks}} \;\cup\; \underbrace{\mathcal{B}_{\text{top-}K}(t)}_{K \times 64\text{ toks}} \;\cup\; \underbrace{\mathcal{B}_{\text{local}}(t)}_{16\text{ previous blocks + current}}$$
Each query thus attends to the first 64 attention-sink tokens (when outside the local window), the most recent 1,024 local tokens (plus its own causal block), and up to $K$ distant blocks retrieved from the middle region $[\text{sink\_blocks},\; \text{local\_start\_blk})$ by the NoPE-Tree router. By construction, the three intervals are strictly non-overlapping, so no token is ever double-counted.

For 32-token tiles aligned within 64-token blocks, the historical budget is $64 + 4{,}096 + 1{,}024 = 5{,}184$ tokens at $K=64$. Each row also sees up to 64 tokens in its current block, giving a maximum of 5,248. A tile starting at an arbitrary chunk offset may cross a block boundary and include part of one additional block. The released training script sets $K=48$ and beam width 48. Both values are 64 for the four-million-token evaluation. We apply a single softmax over the selected support with the token mask $n \le m$.
$$\text{Attn}(q_m) = \sum_{n \in \mathcal{T}(t),\, n \le m} \frac{\exp(q_m \cdot k_n / \sqrt{D})}{\sum_{j \in \mathcal{T}(t),\, j \le m} \exp(q_m \cdot k_j / \sqrt{D})}\, v_n$$
where $\mathcal{T}(t)$ denotes all token positions belonging to blocks in $\mathcal{B}(t)$.

Restricting the support changes how the softmax distributes probability.
1. **Fewer distractors.** Reducing the support can concentrate probability on relevant tokens. Retrieval errors can also remove those tokens altogether.
2. **Normalization on the selected support.** The kernel uses the standard attention equation for retained keys. The sparse and dense outputs may differ whenever the router omits keys with nonzero attention mass.

**Omitted attention mass.** For one head and fixed causal logits, let $S$ be the nonempty set of retained tokens, $\epsilon$ the dense probability outside $S$, and $y_S$ the output renormalized over $S$. If $\|v_i\|_2\leq V$, then
$$y=(1-\epsilon)y_S+\epsilon y_{\bar S},\qquad \|y-y_S\|_2\leq 2V\epsilon.$$
This follows by conditioning on membership in $S$ and using the triangle inequality, taking $y_{\bar S}=0$ if the complement is empty. The error is zero when all tokens are retained. For a diagnostic bound, partition the omitted keys into groups $b$ of size $n_b$. Let $I$ and $R$ be the unrotated and rotated coordinates and $m_b,r_b$ the midpoint and radius on $I$. An upper bound for a scaled logit in group $b$ is
$$U_b=\frac{q_I^\top m_b+|q_I|^\top r_b+\|q_R\|_2\max_{i\in b}\|k_{i,R}\|_2}{\sqrt D}.$$
By Cauchy--Schwarz and the box inequality, the omitted partition sum is at most $A=\sum_b n_b\exp U_b$. With selected partition sum $Z_S$, we obtain $\epsilon\leq A/(Z_S+A)$. These inequalities assume the same keys, values and query in both computations and exact extrema. They do not bound downstream model error. The damped router does not compute this certificate. Its scores can underestimate the true maximum, and the undamped diagnostic can be loose.

## 4. Systems: Fused Triton Kernels & CPU-Offloaded FP8 KV

The inference implementation separates the attention kernel from KV placement. We describe the training memory requirements independently.

### 4.1 Fused Triton Block-Sparse FlashAttention

We implement two fused Triton forward kernels for NoPE-Tree: a **direct kernel** for GPU-resident KV caches and a **staged-scratchpad kernel** for CPU-offloaded serving (§4.2). Both follow the [FlashAttention-2](https://arxiv.org/abs/2307.08691) tiling structure while iterating only over each query tile's active block list.

- **Grid & tiling:** The launch grid is `(N_q_tiles, H_q, B)` with `BLOCK_M = 32`, `BLOCK_N = 64`, `HEAD_DIM = 256`, `num_warps = 4`, and `num_stages = 2`. Each thread block loads one tile of 32 queries for head `pid_h`, maps to KV head `pid_kv = pid_h // G`, and loops only over the `n_blks` block indices selected for that tile. Online softmax statistics (`m_i`, `l_i`, `acc`) are maintained in FP32 using base-2 exponentials (`exp2` with scale $1 / (\sqrt{D}\ln 2)$).
- **On-the-fly FP8 $\rightarrow$ BF16 register cast:** Keys and values are quantized to 1-byte `float8_e4m3fn` (clamped to $[-440, 440]$ on write to avoid E4M3 overflow) and stored in memory at half the footprint of BF16. Inside the inner loop, each KV block is loaded directly in FP8 and cast to BF16 in registers immediately before `tl.dot`, cutting KV memory bandwidth in half without materializing BF16 copies in HBM.
- **64-bit (`int64`) pointer addressing:** At 4M tokens, the KV head stride is `stride_kh = 4,000,256 * 256 = 1,024,065,536` elements. For the fourth KV head (`pid_kv = 3`), the head offset `3 * 1,024,065,536 = 3,072,196,608` exceeds the signed 32-bit integer limit ($2^{31} - 1 = 2{,}147{,}483{,}647$). Under Triton's default `int32` index arithmetic, this silently wrapped negative and corrupted attention outputs with NaNs at 4M context. Casting all program IDs, token offsets, and loaded block indices to `tl.int64` completely eliminates the overflow.
- **Zero-copy strided slices & prefill hygiene:** Pre-allocated KV caches are passed as views `k[:, :, :end, :]` without calling `.contiguous()` (we check only `k.stride(-1) != 1`, since the kernel consumes arbitrary `stride_kh`). During chunked prefill, we also pass `logits_to_keep = 1` to the language-model head, avoiding a needless 15.16 GiB allocation for `[1, 32768, 248320]` intermediate logits.

At 8,192 tokens and head width 256 in BF16, the maximum absolute difference from a PyTorch implementation using the same selected keys was 0.00781. The mean was 0.000020. The original suffix mutation test cut the input at an aligned tile boundary. Section 5.1 describes why that check missed two routing errors.

### 4.2 FP8 cache placement and host transfers

Even with a 4× smaller hybrid KV cache and FP8 quantization, a 4,000,000-token KV cache still requires **65.5 GB**—too large to fit alongside model weights on a 48 GB L40S or leave meaningful batch headroom on an 80 GB H100.

The historical offload implementation divides work between host RAM and GPU memory.

1. **Cold FP8 KV blocks in pinned host RAM (0 GB GPU VRAM):** All $65.5\text{ GB}$ of FP8 K and V blocks reside in pinned host DDR5 RAM in a block-major layout `[H_kv, max_blocks, 64, 256]`, so every 64-token block is contiguous in host memory for fast DMA.
2. **GPU index.** The original buffer stores both BF16 extrema on 62,500 leaves across four KV heads and eight layers of width 256. This costs $62{,}500\times4\times8\times256\times2\times2=2.048$ GB. Caching midpoints and radii for the leaves and 3,907 parents costs a further 2.176 GB. Neither figure includes staging or temporary allocations. The incremental version below keeps packed boxes on the 192 indexed coordinates, about 1.63 GB plus unfinished groups.
3. **Deduplicated block staging & dual-indexed Triton kernel:** On each prefill chunk or decode step:
   - New BF16 K/V tokens are quantized to FP8 on GPU (halving PCIe write traffic), written into their block-major slots in pinned host RAM, and used to update the GPU leaf bounds in place. During decode, the upper tree is cached and rebuilt only when a new 64-token block starts.
   - The GPU-resident 2-level tree routes every query tile to its selected logical block IDs (`OrigIdx`).
   - For each KV head $h \in \{0, \dots, 3\}$, we deduplicate the selected logical block IDs across all query tiles in the step (`u_h = unique(OrigIdx[h])`), remap each logical ID to a compact scratchpad slot via binary search (`StageIdx = searchsorted(u_h, OrigIdx[h])`), and copy *only* those $U_h$ unique FP8 blocks from pinned host RAM into a tiny GPU scratchpad `[1, H_kv, U_max, 64, 256]`.
   - Finally, the staged Triton kernel runs block-sparse FlashAttention using **dual indexing**: `StageIdx` addresses the physical slot inside the GPU scratchpad (`KStage`, `VStage`), while `OrigIdx` supplies the true logical sequence position (`o_blk * 64 + offs_n`) for exact causal masking and sequence-length bounds.

**Staged copy check.** The staged implementation completes the host copy before reusing its buffer. On one L40S, the checked prefill and decode outputs matched those from GPU-resident FP8 entries exactly. This comparison tests the transfer of already quantized values. It cannot establish equivalence to BF16 or diagnose the cause of discrepancies seen during development.

**Host transfer costs.** At a nominal 32 to 64 GB/s, transferring all 65.5 GB for one dense decode step would take roughly one to two seconds before overlap or overhead. A sparse step with 5,248 positions per head needs at most 86 MB across the eight global layers, excluding indices. These estimates concern one decode row. During prefill the union over many query tiles may be much larger. The historical L40S serving run used 15.24 GB of allocated GPU memory at four million tokens.

**Maintaining the streaming index.** For fixed chunk size $C$, recomputing all prior summaries on each chunk incurs $O(N^2/C)$ aggregate work, even when the search itself is subquadratic. Our incremental variant stores packed midpoints and radii once for each completed node. It keeps the exact extrema of the unfinished group at each level and up to one leaf of ungrouped keys. Parent extrema therefore never have to be recovered by inverting rounded midpoints. A partially written node is ineligible under the prefix-only rule. A strided child-scoring kernel reads the visible prefix directly, avoiding an additional full copy per chunk. The number of completed nodes across levels is a geometric sum, yielding linear construction work in the number of keys at fixed geometry. A fixed number $s$ of full-history readout rows adds $O(sN)$ work. Extending a full read through $g$ generated tokens adds $O(gN+g^2)$. The latter cost matters for long outputs.

### 4.3 Memory-Efficient Training Backward

For continued pretraining up to 128K tokens, we freeze the 24 Gated DeltaNet layers and all MLPs, updating only the 8 NoPE-Tree attention layers (293.61M / 4,205.8M = 6.98% of parameters). Routing indices are computed under `no_grad()` so block selection acts as a discrete hard-attention support while full gradients flow through `Q`, `K`, and `V` on every selected block.

A naive PyTorch block-sparse backward that materializes float32 `[T, G, B_q, M * B_blk]` attention logits and probabilities runs out of HBM well before 64K tokens. We avoid this by processing query tiles in chunks of `tile_chunk = 32` (1,024 query tokens per chunk):

1. **Block gather + fused SDPA:** For each 32-tile chunk, we gather only the selected K and V blocks into `[B, H_kv, T, M_max * 64, D]`, build the exact boolean causal mask (ensuring any padded query row has at least one unmasked entry and zeroing its output afterward to prevent NaN gradients), and call PyTorch's fused `scaled_dot_product_attention`. No float32 attention matrix is ever materialized in HBM.
2. **Per-chunk non-reentrant gradient checkpointing:** Whenever `N_q_tiles > 32`, each 32-tile chunk is wrapped in `torch.utils.checkpoint.checkpoint(..., use_reentrant=False)`, recomputing the chunk's gathered K/V tensors on the fly during backward.

Checkpointing bounds the temporary attention workspace per chunk. Activations outside the chunk, KV tensors and routing outputs still grow with sequence length.

---

# 5. Experiments and Results

We distinguish the historical evaluation, the corrected prefix-only router and the new matched experiments. We report model, cache precision, device count and prompt construction for each timing regime. A synthetic attention layer, a full prompt prefill and an entire generated answer measure different operations.

---

## 5.1 Correctness, Causality, and Bitwise Offload Parity

We compare the kernels and CPU-offload path against reference implementations and report the scope of each check.

- **Triton vs. PyTorch reference parity.** On a full attention layer ($L = 8{,}192$, $H_q = 16$, $H_{\text{kv}} = 4$, $D = 256$, BF16), the fused Triton forward kernel matches an eager PyTorch implementation of the exact same selected block set with `max_diff = 0.00781` (1 BF16 ULP at unit scale) and `mean_diff = 0.000020`.
- **Causality checks.** The original suffix mutation at position 4,096 produced zero change on the prefix. That aligned test leaves both the tile and parent boundary cases untested. Two new deterministic counterexamples in `test_causal_routing.py` change the first output by perturbing a later query or a future key with the original router. Prefix-only routing passes both checks and randomized suffix perturbations at five unaligned cutoffs over three seeds. These checks use the PyTorch reference path.
- **Synthetic 262K needle retrieval.** In a 262,144-token synthetic attention needle test with unit-norm random distractors and a single planted key-value pair, NoPE-Tree recovers the target value vector with cosine similarity `0.99922`.
- **CPU-offloaded vs. GPU-resident FP8 KV parity.** On an NVIDIA L40S, comparing the staged-DMA CPU-offload path (`float8_e4m3fn` blocks pinned in host DDR5 RAM, 2-level tree on GPU) against the GPU-resident FP8 KV buffer gave zero reported maximum absolute difference across chunked prefill and autoregressive decode: `max_diff = 0.000000` on Chunk 0 (16K), `max_diff = 0.000000` on Chunk 1 (32K), and `max_diff = 0.000000` on single-token decode ($L_q = 1$).

---

## 5.2 Single-Layer Prefill Scaling on H100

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

**Reusing keys across grouped heads.** A separate H100 run fused child scoring and processed two query heads from each group together. All 131,072 selected page lists matched the strict reference on the random test input. The maximum BF16 output change relative to the same sparse reference was 0.0004883. Six alternating trials at 1,048,576 tokens gave medians of 855.152 ms for the reference and 453.056 ms with both changes. Three subsequent dense calls with expanded KV had median 33,770.051 ms. The resulting ratios are $1.89\times$ over the strict reference and $74.54\times$ over this dense layer. Equality of selected pages on a single input cannot establish numerical parity for arbitrary inputs.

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

The historical serving run used a single 48 GB L40S with 96 GB of host RAM. The 4M FP8 archive occupied 65.5 GB of host memory. GPU allocations included weights, index summaries and a staging buffer. At four million tokens, the ratio between the resident measurement on an H200 (83.0 GB) and the offloaded measurement on an L40S (15.24 GB) was $5.45\times$. These two allocations used different devices and execution paths. The 3M result below uses a shorter prompt.

- **Live 3M-token cross-file code query (`2,998,894` tokens, `22.56 MB` HTTP payload).** Three Python modules are buried at `540K`, `1.56M`, and `2.52M` tokens (`BASE_RATE_BILLING = 37`, `x * 4 + 19`, `run_billing()`). The server returns the exact trace `run_billing() calls compute_billing(37), which returns 37 * 4 + 19 = 167.` in `312.81 s` prefill (`318.89 s` total) at **`14.63 GB` peak GPU VRAM**—leaving over `33 GB` of VRAM free on the 48 GB L40S.
- **Live 4M-token stress test (`4,000,080` tokens).** The full 4M-token context completes cleanly on the same single L40S in `326.39 s` prefill at **`15.24 GB` peak GPU VRAM**. The separate parity test compares two ways of reading the same quantized keys and values.

---

## 5.6 Historical LongBench v2 & WikiText-103

To test zero-shot NoPE-Tree beyond synthetic retrieval and code traces, we evaluate directly on real natural language—without any fine-tuning—on the `WikiText-103` (Merity et al., 2017) test split (at 16K and 32K tokens) and a 24-question subset of `THUDM/LongBench-v2` (Bai et al., 2025; 24 real long-context documents averaging `39,855` tokens). Table 4 reports the head-to-head comparison against dense `Qwen3.5-4B` together with a radius-damping ablation over $\lambda \in \{1.0, 0.25, 0.10, 0.0\}$ on a 12-question LongBench v2 subset.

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

The 24-question subset yielded ten correct responses per method. The historical evaluation used a short answer budget and could truncate a question at the end of a long document. Equal totals on this subset leave substantial uncertainty about performance. In the separate 12-question sweep, both the centroid and radius weight 0.10 settings recovered six answers. These totals alone cannot establish a causal mechanism for the effect of damping.

**Historical one-million-token WikiText-103 trial.** The earlier driver drew offsets in a tokenized slice of the first 20,000 WikiText-103 training rows. It wrapped and repeated the slice as needed. The background could repeat and differ between methods. With three trials per task, the reported tracking scores were 2/3 at 262K and 1/3 at one million tokens. All three routing configurations missed all three multi-key prompts at one million tokens. The experiment combines position scaling, retrieval and answer formatting. Section 5.11 uses disjoint corpus windows and fixed per-example inputs.

---

## 5.7 Historical comparison of five routers on RULER at 128K

The historical study compared dense attention and four sparse configurations on NVIDIA RULER (Hsieh et al., 2024) at **131,072 tokens** (12 official tasks × 10 samples = 120 samples per method) on pretrained `Qwen3.5-4B`. Every sparse method uses the same block counts (one sink, up to 64 retrieved blocks, 16 previous local blocks and the current block) and token-level causal mask. Table 5 reports overall accuracy, wall-clock runtime, speedup over dense attention, and key multi-needle, tracking, and multi-hop QA breakdowns.

| Method (128K, Zero-Shot, Matched Blocks) | RULER Avg | Time (s) | Speedup | `qa_1` | `qa_2` | `niah_multivalue` | `vt` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Dense (fixed causal) | 78.22% | 1,433.2 | 1.00× | 80.0% | 50.0% | 77.5% | 72.0% |
| **NoPE-Tree (flat NoPE, $\lambda=0.10$, Ours)** | **64.24%** | **614.9** | **2.33×** | 50.0% | **40.0%** | **57.5%** | 70.0% |
| NoPE-Centroid (NoPE, $\lambda=0.0$) | 63.22% | 617.5 | 2.32× | 40.0% | 30.0% | 52.5% | 72.0% |
| Quest-Full (RoPE+NoPE, $\lambda=1.0$) | 58.01% | 637.4 | 2.25× | 50.0% | 10.0% | 52.5% | 72.0% |
| NoPE-Quest (NoPE only, $\lambda=1.0$) | 56.06% | 632.5 | 2.27× | 50.0% | 20.0% | 50.0% | 76.0% |

*Table 5: Controlled 5-way zero-shot Official NVIDIA/RULER comparison at 131,072 tokens on `Qwen3.5-4B` (12 official tasks × 10 samples = 120 samples per method; identical block counts across all sparse routers).*

At 131,072 tokens there are only 2,048 leaf blocks, below the 4,096-node cap. All four sparse configurations used a flat scan at this length. This comparison tests the scoring function, without measuring the benefit of a hierarchy. Radius damping scored 1.02 percentage points above centroid-only routing and 13.98 points below dense. The experiment provides no direct test of why scores differ. With ten examples per task, a single binary answer can change a task score by ten points. The historical driver also omitted the answer continuation supplied by RULER and timed the first invocation of each method.

## 5.8 Matched full-model prefill at four million tokens

We ran all 32 layers of the original Qwen3.5-4B on two prompts. Each contained three six-digit codes at 15%, 50% and 85% depth in repeated text. The two seeds change the codes. We required the full ordered answer to match exactly. All subsequent sparse experiments use prefix-only routing. The [experiment guide](../QWEN.md) links the commands, inputs by seed, and trial records.

Each pair used the same three H200s, BF16 weights and resident BF16 cache, $16\times$ YaRN and 32,768-token chunks. We placed layers 0–10, 11–21 and 22–31 on separate devices. Both methods used batch size one without the optional pointwise fusions. The sparse method used the reference index, 64 remote pages, 16 preceding pages and one sink. It read all keys on the last 65 prompt rows and resumed sparse routing for generation. Dense used PyTorch FlashAttention with grouped query heads and a lower-right causal mask on rectangular inputs. It skipped index construction. The shared harness reserved leaf buffers in both paths.

After warming up on 65,536 tokens, we synchronized all devices and timed from token IDs on device to the first greedy prediction, then through the answer. We excluded loading, tokenization, compilation and service overhead. We reversed order for the second prompt. Both methods returned both answers exactly with 20 output tokens each.

| Seed, first method | Sparse prefill | Dense prefill | Sparse total | Dense total |
| --- | ---: | ---: | ---: | ---: |
| 82, sparse | 36.062 | 1,642.154 | 37.475 | 1,643.018 |
| 311, dense | 34.783 | 1,635.868 | 36.143 | 1,636.686 |
| Mean | 35.423 | 1,639.011 | 36.809 | 1,639.852 |

*Table 6. Matched four-million-token wall times in seconds. Both prompts use a single retrieval template. Total includes prefill and decoding.*

The ratios of summed times were $46.27\times$ for prefill and $44.55\times$ through completion. After the first prediction, sparse decoding took a mean of 1.387 s versus 0.841 s for dense. The busiest device allocated 57.096 GB for sparse and 56.281 GB for dense. The speedup is specific to long prefill. We did not measure serving throughput.

We separately tested an incremental index, fused normalization and SwiGLU, and an FP8 cache. Mean prefill was 79.23 s on one H200 with 16,384-token chunks and 29.16 s on three H200s with 32,768-token chunks. Peak allocated memory per device was 77.61 and 31.55 GB respectively. Both runs recovered both answers. Multiplying latency by device count gives 79.23 and 87.48 GPU-seconds. The shorter latency cost 10.4% more GPU-seconds. Changing cache precision and kernels precludes using these times in the BF16 speed ratio.

## 5.9 Prefix-only routing on all 13 RULER tasks

In an initial 12-task pilot with three examples per task, the strict sparse model scored 43.47%, rising to 71.81% when we read all keys for the last 65 prompt rows. Dense scored 78.47%. This pilot used the historical prompt format and motivated the following readout comparison.

We generated ten samples per task at a requested length of 131,072 tokens using NVIDIA RULER and its base template. We applied the Qwen chat template with thinking disabled and appended the supplied answer continuation. Generation was greedy with task-specific limits. The official scorers award partial credit on some tasks. We report the unweighted mean of task scores. Each run used the original weights, one H200 and BF16 caches without YaRN. The router scanned the flat index at this length. Ratios compare summed times after warm-up. Generated lengths may differ.

On seed 97, dense scored 96.92%. Reading all keys for the last 65 prompt positions and then generating sparsely scored 87.19%. Extending the full read to 512 positions and all generated tokens scored 88.12%. This last method took 327.26 s for prefill and 429.70 s through the answers, versus 816.22 s and 917.89 s for dense. It beat dense on one example, tied on 108 and lost on 21. The paired 95% bootstrap interval for the difference was $[-12.42,-5.23]$ percentage points. Omitting the supplied continuation reduced the dense and 512-row scores to 83.85% and 80.28%. Variable tracking fell from 100% to zero for all three methods. This sensitivity limits comparisons across prompt formats.

We used four tasks from this seed for development, covering multi-key retrieval, multi-value retrieval, one question-answering task and common-word extraction. With the 512-row readout, the reference score was 66.38%. Adding up to 64 more pages by rank, by uniform spacing or by proximity gave 79.00%, 78.75% and 86.88%, respectively. We chose the larger local window and tested it on all tasks with a new seed, 211. The three methods saw identical prompts of 120,805 to 131,045 tokens in this second run.

| Method | Score | Prefill (s) | Total (s) | Prefill ratio | Total ratio |
| --- | ---: | ---: | ---: | ---: | ---: |
| Dense | 95.38% | 817.53 | 922.49 | $1.00\times$ | $1.00\times$ |
| 16 preceding pages | 87.94% | 327.97 | 442.15 | $2.49\times$ | $2.09\times$ |
| 80 preceding pages | 90.94% | 357.21 | 467.14 | $2.29\times$ | $1.97\times$ |

*Table 7. Fresh RULER comparison on 130 prompts. Both sparse configurations retain 64 remote pages and read all keys for the last 512 prompt rows and during generation. Ratios use dense time in the numerator.*

The larger window gained 3.00 percentage points on the smaller one, with 11 wins, 118 ties and one loss. Prefill took 8.9% longer and total time rose 5.7%. Common-word extraction rose from 64% to 93%, and multi-value retrieval from 72.5% to 82.5%. Together these explain the net gain. The larger window still trailed dense by 4.45 points, with 116 ties and 14 losses. On the second question-answering task both sparse methods scored 40% versus 70% for dense. The 95% paired intervals for the larger window minus the smaller one and minus dense were $[1.50,4.69]$ and $[-6.96,-2.15]$ points. We resampled examples in pairs within tasks 10,000 times. These intervals condition on the chosen tasks and seed.

## 5.10 LongBench v2 with a 131,072-token input limit

We evaluated all 503 questions using the zero-shot benchmark prompt and the Qwen chat template with thinking disabled. We alternated method order by question on one H200 with BF16 weights and cache. The sparse prefix used 16 preceding pages and a full read for the final 512 prompt rows and generated tokens. We kept equal amounts from the beginning and end of any overlong prompt, including the question and choices. The 205 capped examples retained 26.87 million of 117.97 million original input tokens (22.8%). The omitted text may contain the answer.

| Input | Questions | Dense correct | Sparse correct | Prefill ratio | Total ratio |
| --- | ---: | ---: | ---: | ---: | ---: |
| Uncut | 298 | 95 | 94 | $1.79\times$ | $1.49\times$ |
| Middle removed | 205 | 70 | 67 | $2.51\times$ | $2.21\times$ |
| All | 503 | 165 (32.80%) | 161 (32.01%) | $2.23\times$ | $1.87\times$ |

*Table 8. LongBench v2 direct answers, greedy generation up to 128 tokens. Each method emitted 10,783 tokens in aggregate. Ratios compare summed dense and sparse times within each group.*

Sparse prefill took 843.32 s versus 1,877.35 s and finished sooner on 490 questions. Through the answer the corresponding totals were 1,182.44 s versus 2,216.45 s, with 483 faster responses. Sparse won on 11 questions, tied on 477 and lost on 15. The accuracy difference was $-0.80$ percentage points (paired 95% bootstrap interval $[-2.78,1.19]$ with 20,000 resamples, exact two-sided McNemar $p=0.557$). The interval permits both a loss and a gain. We cannot conclude that the methods have equal accuracy.

We counted all unparseable responses as incorrect. Each method produced 58, overlapping on 56 questions. All reached the output limit. In a diagnostic we appended a five-token continuation and chose the highest logit among A through D. Dense answered 181/503 correctly (35.98%) and sparse 176/503 (34.99%). There were 13 sparse wins, 472 ties and 18 losses (paired interval $[-3.18,1.19]$ points, exact McNemar $p=0.473$). The time ratio was $2.20\times$. The extra prompt tokens also displaced five tokens on capped examples. This diagnostic changes both the input and the decision rule.

## 5.11 Retrieval and reasoning in varied prose

We inserted records in disjoint windows of WikiText-103 training text. Each of three seeds defines three prompts, asking for ordered bindings, the result of a chain of assignments, or an arithmetic calculation across files. The original model used BF16 weights, a resident FP8 cache and one H200. We scored exact answers. At one million tokens with $4\times$ YaRN, individual routing on the final 32 queries scored 0/9, while a full read for the last 512 positions and generation scored 5/9. Two runs with incremental indexing on the same inputs scored 4/9 and 5/9. Greedy answers can vary across executions. Adding retrieved excerpts scored 6/9. All three code questions failed throughout this development set.

For four million tokens we skipped the first 500,000 corpus rows and constructed three new windows using seeds 293, 647 and 971. We used $16\times$ YaRN, incremental indexing, full reads over the final 512 positions and generation, and an output limit of 56 tokens. We alternated order between the original prompt and an augmented prompt. The latter keeps every original token and appends eight 80-token excerpts and separators immediately before the question, adding 678 tokens. We have no matched dense run on these prompts.

| Prompt | Bindings | Tracking | Code | Exact | Prefill (s) | Total (s) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Original | 0/3 | 1/3 | 0/3 | 1/9 | 79.68 | 80.29 |
| With excerpts | 2/3 | 0/3 | 1/3 | 3/9 | 79.96 | 81.93 |

*Table 9. Four-million-token prose probes. Prefill is mean model time to first prediction. Total includes generation and, where applicable, 1.55 s on average for indexing, search, assembly and transfer.*

Excerpts recovered three answers and lost the one correct tracking answer. All 27 inserted records were present in the excerpts. Their placement near excerpt centers may provide a formatting cue. Of these records, 22 fell inside the last 512 query rows. Even among the four questions with all three records in those rows, only two answers were correct. The experiment separates finding the records from using them. Nine questions are insufficient to identify the mechanism behind these failures.

---

# 6. Discussion, Limitations, and Conclusion

## 6.1 Limitations

Three limitations affect how these results should be interpreted.

1. **Limits of the synthetic probes.** In the post-training probe at one million tokens the model dropped the word prefixes while retaining all three numbers. At four million it returned incorrect numbers as well. Formatting alone cannot explain these errors. A controlled training comparison needs matched prompts, untrained and trained weights, multiple seeds and evaluation on unseen tasks.
2. **Coverage.** Our long-prose tests use synthetic questions with inserted evidence. Tasks that require integrating naturally occurring evidence across millions of tokens remain an open problem. A document truncated to an evaluation budget can also lose evidence before the model sees it.
3. **Router cost.** A faster attention kernel does not eliminate routing overhead. Future measurements should separate index updates, beam selection, host transfers and attention under the same software stack.

## 6.2 Applicability to larger models

For $L$ global layers with $H$ KV heads of width $D$, the uncompressed KV cache occupies $2NLHDs$ bytes at $s$ bytes per scalar. The cache width, number of global layers, fraction of unrotated coordinates, expert communication and memory bandwidth vary between architectures. Extrapolating the measured latency to a larger mixture-of-experts model requires additional measurements.

## 6.3 Conclusion

The prefix-only router removed two observed forms of future dependence. At four million tokens, it reduced mean prefill time by a factor of 46.27 in a matched three-GPU experiment on two repeated-background prompts. The benefit was concentrated in prefill. Generating the same short answers took longer after the first token. The separate L40S run demonstrates the memory savings available through offload. On varied prose, reading every cached key at the end still left eight of nine four-million-token answers incorrect. The next question is how to preserve useful intermediate representations throughout a sparse prefix.

---

## References

- Dao, T. (2023). [FlashAttention-2](https://arxiv.org/abs/2307.08691).
- Qwen Team (2026). [Qwen3.5-4B model card](https://huggingface.co/Qwen/Qwen3.5-4B).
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
- Qiu, Z., Wang, Z., Li, X., et al. (2026). On the Design of Qwen3.8-Next Architecture: Evaluation, Efficiency, and Training Stability. *arXiv:2608.30320*.
- Ramirez, S., Whedon, A., Vayani, A., & Vo, P. (2026). [SubQ-1.1-Small Technical Report](https://subq.ai/docs/subq-1-1-small-model-card.pdf). *Subquadratic AI*.
- Subquadratic AI. (2026). [Introducing SubQ Savant](https://subq.ai/introducing-subq-savant).
- Song, C., Wei, J., & Peng, Z. (2026). RBS-Attention: Radius-Bounded Sparse Prefill for Long-Context Large Language Models. *arXiv:2609.20971*.
- Sun, H., et al. (2025). ShadowKV: KV Cache in Shadows for High-Throughput Long-Context LLM Inference. *ICML 2025* (*arXiv:2410.21465*).
- Tang, J., et al. (2024). Quest: Query-Aware Sparsity for Efficient Long-Context LLM Inference. *ICML 2024* (*arXiv:2406.10774*).
- Vaswani, A., et al. (2017). Attention Is All You Need. *NeurIPS 2017*.
- Xiao, C., et al. (2024). InfLLM: Training-Free Long-Context Extrapolation for LLMs with an Efficient Context Memory. *NeurIPS 2024* (*arXiv:2402.04617*).
- Xiao, C., Cho, S., We, J., Niu, Z., Cheng, J., Zhao, Y., Kwon, Y., Xiong, Y., Ma, R., & Liu, J. (2026). OasisKV: Scaling In-Decode KV Cache Beyond HBM with Lookahead Sparse Prefetching. *arXiv:2608.08097*.
- Yang, S., Kautz, J., & Hatamizadeh, A. (2025). Gated Delta Networks: Improving Mamba2 with Delta Rule. *ICLR 2025*.
- Yuan, J., et al. (2025). Native Sparse Attention: Hardware-Aligned and Natively Trainable Sparse Attention. *ACL 2025* (*arXiv:2502.11089*).
