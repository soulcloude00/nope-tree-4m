# Position Blinds the Index: Four-Million-Token Sparse Attention on a Single 48 GB GPU

**NoPE-Tree** selects key pages with a small index over unrotated coordinates. The model
still uses rotary position embeddings and attends in all dimensions on those pages.
The paper studies Qwen3.5-4B. Two independent experiments explore which findings transfer.

[Revised paper](paper/paper.pdf) · [LaTeX](paper/paper.tex) · [Original explainer](video/nope_tree_explainer.mp4) · Haresh K, Forge

## What has been measured

| Track | Strongest evidence | Limit |
| --- | --- | --- |
| [Qwen3.5-4B](QWEN.md) | 46.27× faster prefill than dense across two matched 4M prompts on three H200s | Both used repeated background text. A separate sparse run answered 1/9 varied-prose questions exactly at 4M. |
| [Gemma 4 31B Persona](gemma4/README.md) | One H100 with host memory processed the same 4M history in 31m29s vs 60m37s after changing page transfers | All 25 answer hashes were unchanged. The cached 32-row readout answered only 1/5 questions exactly. [Searching the original text](gemma4/SEARCH.md) is a separate experiment. |
| [Recurrent byte model](recurrent/README.md) | A 360,960-parameter attention-free model reached 1.7571 bits/byte versus 1.8183 for a windowed Transformer with the same memory on WikiText-2 | The Transformer scored the stream faster. The [11M dialogue experiment](recurrent/dialogue/README.md) counts bytes and tests complete replies. |

**Qwen on more varied inputs.** On 130 fresh 128K RULER questions, increasing the local
window lifted the score from 87.94% to 90.94%, with 8.9% more prefill time. Dense scored
95.38%. The wider sparse setting was 2.29× faster at prefill. On all 503 LongBench v2
questions with a 131,072-token input cap, sparse got 161 right and dense got 165 right.
Sparse prefill was 2.23× faster. See [prompts, timings, and paired comparisons](QWEN.md).

**Reusing a conversation.** On one L40S, [Qwen with host KV](QWEN.md#one-4m-conversation-on-that-l40s)
needed 474 s to prepare a 4M-token history and a median of 94 ms for the first token
on five follow-ups. Only the absent-record answer was correct. In a separate
[Gemma test on eight 65,536-token histories](gemma4/ROUTING.md#faster-reads-from-a-resident-prefix),
the split read reduced median first-token time from 174 to 69 ms with the same 31/40
correct answers. Both measurements exclude the cost of loading model weights.

**[Changing memory length at read time](recurrent/retuning.md#does-the-effect-repeat-across-training-seeds).**
A new readout of two recurrent states reduced small-model WikiText-2
test loss by 0.72% across three seeds at equal parameter count. It doubles
the recurrent state. Two of four external texts improved on average.

**[Training through 100M parameters](recurrent/scaling.md).** On an L4,
an 11M recurrent model scored 1.549 bits per byte on WikiText-2 versus
1.591 for an 11M Transformer with the same phrase memory. The cached
Transformer processed the test stream in 4.06 seconds versus 4.77 for
recurrence. A 100M grouped model still trailed the 11M recurrent model
on loss at this training budget. A separate multiple-match memory improved
both small models, reaching 1.646 for recurrence and 1.688 for attention.
On the [retained larger checkpoints](recurrent/scaling.md#multiple-matches-through-100-million-parameters),
the same memory lowered loss from 1.547 to 1.476 for an 11M model
and from 1.611 to 1.526 for the 100M model.

**Try the attention-free model.** The [local demo](recurrent/README.md#try-a-local-continuation)
generates text without a GPU. With three four-million-byte histories,
a [cursor that follows an earlier source](recurrent/recall.md) recovered
72/72 codes from repeated cues, matching literal search. It recovered
0/72 with changed wording. A separate word index can exploit shared
field names and identifiers on those same examples.

An optional [second tab](recurrent/README.md#try-the-two-modes-together) demonstrates
a separate recurrent classifier trained to read station records.
In [matched small-model tests](recurrent/README.md#matched-recurrent-and-transformer-classifiers),
it reached 95.8% versus 94.8% for a pretrained Transformer when both learned the
alternate terms. With those terms withheld from task training, it scored
45.7% versus 60.6% on reworded questions.
[Reusing the frozen text encoder](recurrent/README.md#transferring-unfamiliar-field-names)
preserved all familiar answers. It returned 89.2% of the codes correctly
on the three alternate names, but just **64.7%** also used the intended
word and field. Letters alone achieved 66.0% on that stricter check.
With nine names starting with different letters, accuracy fell from 35.1%
to 27.9%, and just 2.7% passed the stricter check.

[Earlier questions in the same session](recurrent/frames.md) raised
accuracy on the three alternate names to 94.4%, with 90.7% passing the
stricter check. Spelling alone tied those scores. With nine different
initials the combined rule fell back to the original 35.1%. On a separate
[quotation test](recurrent/recall.md#held-out-prose), skipping greedy
steps with a forced winner preserved all 72 generated answers and cut
median paired response time by a factor of 3.23 on a resident history.

**[Reopening a saved history](recurrent/opening.md).** At 11M parameters,
the CPU model needed a 10,352-byte state file and the original four million
bytes. Median reopening took 104 ms with local files cached and weights
loaded. The first full pass took 410 s. A separate 299 ms approximate
first pass changed seven of 72 generated answers.

## Core Idea

For a fixed query in the indexed coordinates, a min/max box gives the bound

$$\max_{k \in b}\; q \cdot k \;\le\; q \cdot k^{\text{mid}}_b + |q| \cdot k^{\text{rad}}_b.$$

Multiplying the radius term by $\lambda < 1$ gives a ranking heuristic. For example, with a query of
1 and keys of −1 and 1, the true maximum is 1 while the damped score is $\lambda$. Bounding the NoPE
coordinates alone also leaves the rotated contribution to the full attention logit unconstrained.

Rotating a coordinate pair can widen its axis-aligned box, depending on the keys and the angles.
Large groups of pages can also lose selectivity. For Qwen3.5-4B we index 192 of 256 coordinates in
each of eight global attention layers. The other 24 layers keep their gated recurrent computation.
With 64-token leaves, a branching factor of 16 and a root cap of 4,096, the largest box covers 1,024
tokens at 4M. We use $\lambda=0.10$ for the damped score.

A four-million-token FP8 KV cache takes 65.54 GB in host memory when offloaded. The original GPU
index uses 2.05 GB for leaf extrema plus 2.18 GB for cached box centers and radii. The packed
incremental index needs about 1.63 GB for completed boxes. These are decimal sizes for eight
layers, excluding weights, temporary storage and rounding at page boundaries.

### Causality in tiled prefill

The original Qwen runs used tile means and partially overlapping parent boxes. The token mask applies
after page selection. A later query or key can therefore change an earlier row's selected pages.
The aligned suffix check in the original paper missed these cases. The [regression tests](test_causal_routing.py)
reproduce both and check unaligned prefix invariance. New configurations default to
`HSSAConfig(strict_causal=True)`. This uses the first query of each tile and descends the complete
children of a boundary parent without scoring its full box. The historical controls set `strict_causal=False` explicitly.
[New Qwen experiments](QWEN.md) measure the prefix-only router on the full model, including
the accuracy gap observed on 128K RULER and a final-query read that reduces it.

---

## Four-million-token Qwen timings

On two synthetic 4M prompts with a BF16 cache, the [matched full-model experiment](QWEN.md)
averaged **35.42 seconds sparse vs 1,639.01 seconds dense** on three H200s. That is
**46.27× faster prefill and 44.55× faster through each 20-token answer** by the ratio of
summed times. Decoding alone was slower. The 4M speed comparison used resident BF16 KV.
The 48 GB serving result below used offloaded FP8 KV on a different machine.

In separate FP8 trials, [Qwen3.5-4B](QWEN.md) processed four million tokens through all 32 layers in **29.16 s on
three H200s**, 79.23 s on one H200 or 85.54 s on one H100. Each is the mean time to the
first prediction on two repeated-background prompts using a GPU-resident FP8 cache and
BF16 weights. All three codes were correct on both prompts. The three-GPU configuration
used 10.4% more GPU-seconds than the single H200 configuration. These warmed runs exclude
tokenization and network time. See the [matched controls and accuracy limits](QWEN.md).
The [Gemma 4 experiments](gemma4/README.md) use a separate 31B model and host memory.

## Original results and subsequent checks

Sections 1–3 describe the original runs. Their routing and scoring have known limitations. See sections 4–5 for corrections and new kernel measurements.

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
- **Single 48 GB L40S Serving (CPU-Offloaded FP8 KV):** Live **2,998,894-token** cross-file code query answered exact (`167`) in **`14.63 GB` peak GPU VRAM**; **4,000,080-token** run completed in **`15.24 GB` peak GPU VRAM**. A separate 32K parity check measured zero maximum output difference against GPU-resident FP8 KV.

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

## Reproduce

Run CPU checks from this directory with PyTorch, Transformers with Qwen3.5 and Gemma 4 support,
and pytest. These checks do not download model weights or launch cloud jobs.

```sh
python -m pytest -q test_*.py gemma4 recurrent
python score_probes.py
python -m recurrent.summarize recurrent/results/*.json
```

For GPU experiments follow [Qwen](QWEN.md), [Gemma](gemma4/README.md), or
[recurrent](recurrent/README.md). Modal commands incur compute charges. Each report links to
the corresponding raw results and states what is included in its timings. The [original engineering
log](PAPER_LOG.md) and video preserve early measurements. Use the revised paper for current claims.

- [Router and attention](hssa_core.py), [packed index](incremental_tree.py), [Qwen adapter](qwen35_hssa.py)
- [Matched model runs](eval_4m_modal.py), [readout evaluations](qwen_readout.py), [kernel measurements](verify_scaling_modal.py)
- [Original training driver](train_modal.py), [experimental single-request server](serve_modal.py)
- [Paper build](paper/compile_modal.py), [raw measurements](results/)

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
