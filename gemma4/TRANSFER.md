# Reading Gemma pages from host memory

The [staging kernel](staged.py) can read complete BF16 pages from page-locked
host memory. The earlier path first gathered the missing pages into a CPU tensor
and then copied it onto the GPU. Both paths deduplicate pages, reuse previously
closed pages and reconstruct the same K and V. The mapped kernel synchronizes
the stream before releasing the source tensor. It uses 64-bit indexing to address
more than two billion BF16 values.

This is an opt-in path for one H100 and the tied 512-dimensional Gemma global
projection. Set `TreeConfig(fused=True, offload_after=0, mapped=True, sliding_kernel=True)`
in the research runner. Four million positions need 163.84 GB of host storage
for the projection archive alone. Pinning it makes that RAM unavailable to the
OS for paging. The default path leaves it pageable.

## Transfer microbenchmark

We sampled sorted, unique 64 KiB pages from a 250,000-page archive with 16
CPU threads. Each row gives the median of five trials, rotating order after
a warm-up. [The benchmark](../results/gemma4_transfer.json) compared every
transferred page against the source bytes. No mismatches occurred.

| Pages | Pageable gather | Pinned scratch buffer | Mapped archive | Pageable / mapped |
| ---: | ---: | ---: | ---: | ---: |
| 256 | 4.91 ms | 3.42 ms | 1.59 ms | 3.08× |
| 2,048 | 33.21 ms | 19.37 ms | 10.63 ms | 3.12× |
| 8,192 | 118.33 ms | 76.64 ms | 41.36 ms | 2.86× |
| 14,000 | 191.01 ms | 162.85 ms | 70.50 ms | 2.71× |

## Paired full-model check

[Two disjoint 131,072-token WikiText-103 windows](../results/gemma4_transfer_model.json)
contain the synthetic records used in the conversation probes. One allocation
ran both paths on the same model, with the order reversed for the second
window. All 60 layers processed every token in 2,048-token chunks. Both paths
warmed up for 8,192 tokens before the clock started. Times exclude loading
weights and allocating the host archive. The full next-token logits matched
bit for bit after every 32,768 tokens for both windows, eight checks in total.

| First method | Pageable | Mapped |
| --- | ---: | ---: |
| Pageable | 38.925 s | 30.936 s |
| Mapped | 39.311 s | 30.950 s |
| Mean | 39.118 s | 30.943 s |

This reduced the mean processing time by 20.9%. Peak allocated GPU memory
was 65.53 GiB. The microbenchmark speedup applies only to the page transfer.

```sh
export MODEL_VOLUME
modal run --detach --write-result /tmp/transfer.json eval_gemma4_modal.py::staging
GEMMA_TIMEOUT=600 modal run --detach --write-result /tmp/model-transfer.json eval_gemma4_modal.py::run --model "$MODEL_PATH" --experiment transfer --length 131072 --seed 197
```
