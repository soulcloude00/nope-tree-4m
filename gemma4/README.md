# Causal routing on Gemma 4 31B Persona

This experiment changes the inference algorithm with the original BF16 weights. It uses a single text
sequence. The model has 50 sliding layers and ten global layers. Each global layer shares a K/V
projection across the two normalizations. At four million positions a BF16 archive of those projections
uses 163.84 GB in host memory across ten layers. The corresponding separate K and V tensors would
require 327.68 GB. The values exclude model weights, allocator overhead and temporary buffers.

The router finds both invariant bands from the model frequencies. It scores the first query of each
32-token tile in 384 dimensions, subtracts the best score within each query head, and takes the maximum
within each group. One quarter of the 64-page retrieval budget is reserved for similarity to mean key
signs. This heuristic can promote repeated features and miss singletons. Sinks, 16 preceding local pages
and the current page are added separately. The selected-page softmax uses all 512 channels.
For distances beyond half the native context, key rotation uses a smooth compression. With excess
distance x beyond that threshold h, the position advances by floor(x²/(h+x)). This loses positional
resolution. It does not extend the checkpoint's training horizon.

On shorter prompts the fused kernel can use cached rotated keys and normalized values directly.
For host offload the runner reuses immutable projections from the preceding chunk, transfers missing
pages once per KV head, and reconstructs the two norms and partial rotation in one Triton pass.
Incomplete pages are excluded from reuse. The last 32 queries can each choose their own remote
pages. This avoids relying on a single tile representative across the final question.

## Matched measurements

One H100 80 GB per experiment, PyTorch 2.9.1+cu128 and Transformers 5.23.0. A single process alternated
dense SDPA and sparse on the same model. Six paired trials used three synthetic prompts twice, once
per order. Batch size was one with 256-token prefill chunks. Timing excludes model load, tokenization,
warmup and any service overhead. Decode measures eight steps after the initial prediction, including
work after a stop token. Answers are scored up to the first stop. Repetitions measure timing variability.

| Prompt | Path | Prefill to logits | Decode ms/step | Peak allocated GiB | Correct trials |
| --- | --- | ---: | ---: | ---: | ---: |
| 40,960 | Dense | 17.95 s | 82.04 | 63.89 | 6/6 |
| 40,960 | Resident sparse | 12.33 s | 60.73 | 61.73 | 6/6 |
| 98,304 | Dense | 69.30 s | 132.87 | 71.81 | 6/6 |
| 98,304 | Host sparse | 44.10 s | 76.49 | 59.60 | 4/6 |

The [resident trials](../results/gemma4_resident_40960.json) and [host trials](../results/gemma4_staged_98304.json)
used tiled routing through the end. The paired 95% t intervals for mean prefill seconds saved were
5.30–6.30 and 23.80–27.56 respectively. Both host failures were the same two-hop question.
[Replaying the last chunk](../results/gemma4_tail_98304.json) with individual final queries
recovered Kyoto and kept the two other correct answers. On the two-hop prompt the final 256 tokens
took 3.03 s versus 0.23 s. That follow-up changes chunking and numerical execution along with routing.
It was chosen after inspecting the failure. The synthetic cases use repeated background text and
cannot establish general quality parity.

## Reproduce

Use an existing Modal volume with a local Transformers checkpoint. Each Modal run incurs GPU charges.
Set MODEL_VOLUME and MODEL_PATH to the volume name and the checkpoint's path relative to that volume.

```sh
python -m pytest -q gemma4 test_causal_routing.py test_score_probes.py
python -m gemma4.summarize results/gemma4_resident_40960.json fused
python -m gemma4.summarize results/gemma4_staged_98304.json staged
export MODEL_VOLUME
modal run eval_gemma4_modal.py::run --model "$MODEL_PATH" --experiment fused --length 40960
modal run eval_gemma4_modal.py::run --model "$MODEL_PATH" --experiment staged --length 98304
modal run eval_gemma4_modal.py::run --model "$MODEL_PATH" --experiment tail --length 98304
modal run --detach eval_gemma4_modal.py::run --model "$MODEL_PATH" --length 4000000 --seed 82
```

The long run processes every prompt token. It generates up to 64 tokens after reading three synthetic
codes at depths of 15%, 50% and 85%. Exact match requires all three codes in order. The index probe
is an independent synthetic test of a single layer and cannot demonstrate model recall.

## Independent final queries in the full timed path

The [new 98,304-token run](../results/gemma4_individual_98304.json) includes the extra work in
prefill, with all other model weights and task definitions unchanged. It uses its own contemporary
dense baseline because host-transfer and GPU timings vary between allocations.

| Path | Prefill | Decode ms/step | Peak allocated GiB | Correct trials |
| --- | ---: | ---: | ---: | ---: |
| Dense | 71.19 s | 134.60 | 71.80 | 6/6 |
| Host sparse with 32 final independent queries | 64.93 s | 140.12 | 59.60 | 6/6 |

Median prefill was 1.096× faster. Sparse won all six prefill comparisons and lost all six decode
comparisons. Paired 95% t intervals for dense minus sparse were 3.34 to 9.73 seconds for prefill and
−6.30 to −2.19 ms per step for decode. The three questions had already been used to select the change.
These are regression tests. Unseen questions are needed to assess generalization.

```sh
modal run eval_gemma4_modal.py::run --model "$MODEL_PATH" --experiment individual --length 98304
python -m gemma4.summarize results/gemma4_individual_98304.json individual
```

## Four-million-token Persona run

[One completed model run](../results/gemma4_long.json) with seed 82 produced the exact ordered
three-code answer at 4,000,000 input tokens on one H100 80 GB. The 31B model processed every
position with its original BF16 weights. The 256-token runner took 4,276.619 s to the first
prediction and peaked at 65.606 GiB of allocated GPU memory. The BF16 projection archive alone
needed 163.84 GB of host RAM plus space for the output reserve. See the [prefill trace](../results/gemma4_prefill.json).

The clock starts after local checkpoint load and prompt construction and includes the first-use
compilation inside the model. The run establishes capacity and successful retrieval for one prompt
with repeated text. It provides no estimate of general 4M accuracy. The matched dense controls
above stop inside the model's native context.

## Reducing the cost of the sliding layers

The optional [window kernel](window.py) builds the union of pages intersecting each query tile
and applies both the lower and upper bounds separately to every row. It retains the 1,024-position
window and original scale. Against FP32 SDPA with the same BF16 inputs, the [four shape checks](../results/gemma4_window.json)
had relative L2 errors below 0.0018. One test crosses an unaligned left edge.

[Three 32,768-token prompts](../results/gemma4_tune_32768.json) used four settings each in rotated
order on the same H100. All cases included the 32 individual final queries. Every setting answered
all three correctly. Values are medians of the three prompts.

| Chunk | Sliding attention | Prefill (s) | Decode (ms/step) | Peak allocated (GiB) |
| ---: | --- | ---: | ---: | ---: |
| 256 | Masked SDPA | 16.183 | 76.65 | 59.40 |
| 1,024 | Masked SDPA | 10.644 | 73.97 | 61.26 |
| 1,024 | Window kernel | 9.999 | 74.44 | 61.25 |
| 2,048 | Window kernel | 9.800 | 73.91 | 63.57 |

Larger chunks account for most of the gain. These are comparisons among sparse implementations.
The faster long runner also flattens the tile and head-group dimensions when scoring shared root
boxes and caps reusable device pages at 4,096 per layer. Its second ending streams every archived
projection through an online softmax for the last prompt rows. The key rotation uses a single
distance-compression anchor at the start of the suffix. Generated tokens then resume sparse routing.

```sh
modal run --detach eval_gemma4_modal.py::run --model "$MODEL_PATH" --experiment tune --length 32768
modal run --detach eval_gemma4_modal.py::run --model "$MODEL_PATH" --experiment fast --length 4000000 --chunk 2048
```

### Timed 4M repeat

The [2,048-token run](../results/gemma4_fast_long.json) used the same prompt and H100 class
as the first 4M experiment. It read all 4M positions in 2,649.22 seconds (44 min 9 s) with
32 serial final queries. The previous run took 4,276.62 seconds (71 min 17 s). Time fell
38.1% and peak allocation rose from 65.61 to 71.53 GiB. Several settings and the amount of
warmup changed together. These are separate allocations and a single prompt. The result
compares two sparse implementations. There is no 4M dense Gemma timing.

The [shared prefix](../results/gemma4_fast_prefill.json) took 2,642.68 seconds. Serial
routing of the final 32 tokens added 6.54 seconds, and scanning the entire host archive
instead added 26.03 seconds. Both strategies returned the correct 20-token sequence,
with a further 2.40 and 2.49 seconds respectively through the stop. Replaying the ending
does not constitute an independent second 4M prompt.

## Conversation latency

Loading model weights, importing a history and answering a new message have different costs.
Our tests time the text transformer with the weights on one GPU. These results exclude network,
audio, database and user-interface latency. Every history in this section is synthetic.

### Native attention with a reusable conversation prefix

In [the ordinary chat run](../results/gemma4_chat.json), loading the local checkpoint and
tokenizer took 48.98 s once. We warmed the model, then ran three trials of four prompts on
one H100. Each starts with a variable number of stored user/assistant pairs. A follow-up
asks about a city mentioned in the first pair. All 12 generations mentioned the city.
The medians below use the same history and new question, timed with and without the cost
of initializing the conversation cache. The empty-history prompt names the city directly.

| Previous exchanges | History tokens | New tokens | First token with prefix ready | First token including prefix |
| ---: | ---: | ---: | ---: | ---: |
| 0 | 0 | 38 | 61.59 ms | 61.59 ms |
| 8 | 379 | 36 | 63.82 ms | 133.41 ms |
| 32 | 1,623 | 36 | 62.03 ms | 332.48 ms |
| 128 | 6,671 | 36 | 64.28 ms | 1,445.61 ms |

### Generating answers with CUDA graphs

[StaticDecoder](decoding.py) imports a live dense prefix and replays a single greedy step.
Rotated keys and values in sliding layers share a circular buffer. The global layers use
the smallest tested power-of-two capacity that fits the prompt and answer budget. Device
positions and masks advance on each step. Each decoder holds mutable state for one
sequence. Reset it from the correct prefix before reuse and serialize access to a slot.
This experiment covers native contexts up to 8,192 slots.

We alternate order for four repetitions of each of the same four distinct chat prompts.
Both branches start from the same first prediction. Output is capped at 48 tokens. Decode
rate is total steps divided by total decode time. Answer time includes processing the
new question, the graph's prefix copy and generation. Graph capture is a one-time cost
per size and is outside the warm timing.

| Run | Normal tokens/s | Graph tokens/s | Normal mean through answer | Graph mean through answer | Identical token sequences |
| --- | ---: | ---: | ---: | ---: | ---: |
| [H100, fixed 8,192](../results/gemma4_decode.json) | 10.67 | 24.50 | 4.456 s | 1.996 s | 12/16 |
| [H100, sized](../results/gemma4_buckets_repeat.json) | 10.35 | 28.12 | 4.594 s | 1.755 s | 16/16 |
| [H200, sized](../results/gemma4_buckets.json) | 16.09 | 34.21 | 2.971 s | 1.433 s | 16/16 |

In the fixed-size trial the prompt with eight previous exchanges diverged on all four
repetitions. On each sized trial we checked 47 forced continuation steps per prompt.
Every logit agreed bit for bit between eager and captured execution with the same fixed
cache layout. Compared with the original variable-size cache, the largest relative L2
change over those sequences was 0.01047. Padding and changing the reduction order can
change the next token even when the cache contains the right values. The small sample
cannot establish general equivalence. H100 capture times were 0.44–0.95 s per size.
Different allocations yielded different baseline rates. Compare columns within each row.

### Follow-up questions on an offloaded history

The [cached experiment](chat.py) prepares a single history, restores its sliding state
before each question and overwrites only the continuation. It clears reusable staged
pages between branches. We compare serial queries, independent queries evaluated together
(tile size one), groups of four or 32, and a full scan of the host archive. The packed
kernel shares each staged key and value load across query heads without sharing a softmax
or causal position. Its short-tile GPU checks gave relative L2 errors below 0.0017 against
explicit attention on the same support.

[Five questions at 32,768 tokens](../results/gemma4_cached_32768.json) used one H100 and
a single synthetic conversation with records in WikiText-103 prose. Preparing its history
took 12.04 seconds. Serial independent queries took a median 4.074 s to the first token.
Batching those queries took 0.336 s. Both answered three questions exactly. A full scan
took 0.336 s and answered four correctly. The five question types cover ordered retrieval,
following a chain, a corrected record, arithmetic across files and a missing record.

### Reopening a conversation without a model cache

The [host index](../history_index.py) holds token IDs and postings. It searches rare
single tokens and adjacent pairs, then optionally follows links into other passages for
two rounds. The model reads 256 recent tokens, up to eight excerpts and the current
question. This is retrieval augmentation. The model sees only a small fraction of the
history. No server-side persistence, authentication or eviction policy is included.

The [token-index test](../results/gemma4_lookup_4m.json) used three 4M histories with
different values and disjoint WikiText-103 windows. Index construction took a median
0.92 s after corpus reading and tokenization. Index arrays occupied about 81 MB per history.
Median time to the first token includes searching and formatting the excerpts. It assumes
a prebuilt index and warm model. The recent-only path answered 3/15 exactly, direct search
9/15 and two link rounds 12/15. Two link rounds took 2.32 ms for search and prompt assembly,
then reached the first token after 160.81 ms in total. It missed all three chain questions.

In a [follow-up word-index trial](../results/gemma4_word_lookup.json) we normalized case and
word boundaries. On the original 15 questions it recovered two chain answers but fell to
10/15 overall. On 15 more questions with new phrasing, placements and distractors the same
method scored 6/15. The initial result is sensitive to the record format and distractors.
Word-index offsets are characters within the document. Token-index offsets are positions
in the tokenized prompt.

```sh
python -m pytest -q gemma4 test_history_index.py
modal run --detach --write-result /tmp/chat.json eval_gemma4_modal.py::run --model "$MODEL_PATH" --experiment chat
modal run --detach --write-result /tmp/decode.json eval_gemma4_modal.py::run --model "$MODEL_PATH" --experiment buckets
modal run --detach --write-result /tmp/turns.json eval_gemma4_modal.py::run --model "$MODEL_PATH" --experiment cached --length 32768 --seed 197
modal run --detach --write-result /tmp/lookup.json eval_gemma4_modal.py::run --model "$MODEL_PATH" --experiment lookup --length 4000000
modal run --detach --write-result /tmp/words.json eval_gemma4_modal.py::run --model "$MODEL_PATH" --experiment words --length 4000000
```

## Reuse a live chat

[ChatSession](decoding.py) accepts a complete, templated list of token IDs on every
turn. It verifies the previous prompt is an exact prefix before processing just the
remaining IDs. The remaining IDs include the assistant reply and the next user
message. If the user edits or removes text in the cached prefix, it rebuilds.
Each session owns its slots. Use a dedicated dense text model with a single active
stream and call `clear()` to release its caches. Close the iterator on cancellation.

```python
from gemma4.decoding import ChatSession
from gemma4.runner import load

model, tok = load(model_path)
session = ChatSession(model, capacity=8192)
session.prepare(1024)  # optional warm-up for this size
messages = [{"role": "user", "content": "Suggest two places to visit in Kyoto."}]
text = tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True,
                               enable_thinking=False)
ids = tok.encode(text, add_special_tokens=False)
reply = list(session.stream(ids, max_new=48, stop={1, 106, tok.eos_token_id}))
print(tok.decode(reply, skip_special_tokens=True))
```

Once the live prefix is gone, [archive search](SEARCH.md) can build a shorter prompt
from a precomputed host index. The paired development run answered 30/30 questions
exactly with a median first-token time of 150 ms. The model read a median of 869
tokens. This is a separate workload from the model processing the entire archive.

### Faster host reads

[Mapped archive transfers](TRANSFER.md) reduced paired mean processing time from
39.12 s to 30.94 s for 131,072 tokens, matching logits at all eight sampled points.
On one identical 4M-token conversation they cut initial processing from 60m 37s
to 31m 29s across separate H100 allocations. All 25 generated answers matched
across paths. The fastest cached mode still missed four out of five questions.

### Learned leaf ranking

[The frozen-model training experiment](ROUTING.md) tests whether fitting 240
router coefficients improves both attention coverage and next-token prediction.
The 64-page router selected more teacher mass but lost prediction quality.
On separate validation text, [weighting a sample of otherwise omitted
pages](ROUTING.md#does-the-missing-mass-matter) raised agreement with dense
from 694 to 798 of 1,088 predictions at essentially the same time. This
variant remains opt-in.

On [20 fresh questions](ROUTING.md#do-the-predictions-improve-actual-answers)
at 65,536 tokens the original and learned weighted methods both scored
10/20, below dense at 19/20. On the same questions in 4M archives,
[short-context search](SEARCH.md#new-questions-without-retuning) scored
15/20 with the unchanged index policy, including 0/4 cross-file calculations.

### Same histories, two ways to improve answers

With a [65,536-token sparse prefix on the GPU](ROUTING.md#reusing-the-sparse-prefix-and-reading-all-keys-at-answer-time),
reading all keys for the question and answer improved exact matches from
20/40 to 31/40. Median first-token time rose from 68 to 174 ms after prefill.
A [split read over the same keys](ROUTING.md#faster-reads-from-a-resident-prefix)
reduced the full read from 174 to 69 ms and matched all 40 decoded answers.
With a [4M-token text archive on the CPU](SEARCH.md#following-references),
following code references and diversifying name matches increased the score
from 25/40 to 34/40, including 10/20 to 15/20 on fresh cases. This path feeds
the model a median of 862 tokens. Neither experiment validates general native
4M reasoning.
