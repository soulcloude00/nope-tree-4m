# A recurrent byte model with causal tree memory

At 360,960 parameters, a recurrent model with tree memory scored 1.9467 bits per byte on WikiText-2 at its training length. A similarly sized Transformer with the same memory scored 2.0130. On three structured inputs of four million bytes each, the recurrent model got all three one-byte predictions right in a median 0.881 seconds on one L4. This task supplies exact record addresses.

On continuous held-out prose, an unrestricted reader made prediction worse. [Softening distant reads](#keeping-selected-distant-reads) lowered the recurrent model's loss from 2.0388 to 1.7571 bits per byte, compared with 1.7903 using only a rolling 2,048-byte index. The windowed Transformer with the same rule scored 1.8183 and processed the stream faster.

The [recurrent model](model.py) has **zero self-attention blocks**. It uses a learned diagonal recurrence, a radix tree keyed by short suffixes and a learned gate. It indexes literal byte contexts and is separate from the pretrained Gemma and Qwen experiments. NoPE-Tree in the [main paper](../paper/paper.pdf) indexes projected features.

The [two-anchor recurrent block](retuning.md#does-the-effect-repeat-across-training-seeds)
can use the current input to change which past time scales it reads.
At the same parameter count, mean WikiText-2 test loss across three seeds
fell from 1.75766 to 1.74509 bits per byte. It needs twice the recurrent
state and had higher mean loss on two of four external text files.

**[Scaling and memory experiments](scaling.md)** now include an 11M
comparison with cached attention and a 100M two-rate model trained on one
L4. At 11M the ordinary recurrent model scored 1.549 bits per byte versus
1.591 for cached attention. The cached Transformer trained and scored
the stream faster. A separate [online mixture](scaling.md#combining-the-two-ways-to-weigh-a-match)
lowered test loss from 1.757 to 1.646 on the small CPU model. Its memory
guarantee concerns cumulative log loss. Individual predictions can regress.

**[Following a source across four million bytes](recall.md)** tests greedy
answers with and without a marked question boundary. A separate word
lookup returns the selected line and can abstain. Both controls help
distinguish a correct copy from a learned response to new wording.

The [online question experiment](frames.md) uses earlier unlabeled
questions in the same list. It preserves the original reader's familiar
answers, reaches 94.4% on three alternate names and shows where spelling
alone can do as well or better. Open the exported page at `#alignment`
to try changing the earlier questions.

[Opening a long history](opening.md) compares a first full pass, exact
reopening from saved state and approximate alternatives. With the 11M
model loaded, rebuilding the indexes and restoring state from the
original four million bytes took a median 104 ms on one CPU thread.

## Bit, a conversational branch

[Bit](dialogue/README.md) emits one bit at a time, with a slower update every
eight bits. It learned three short copy registers. At 11M parameters it can
reproduce names and codes while struggling with topic changes and reasoning.
The [GPU study](gpu/README.md) separates accuracy with a phrase reader, dense
and recurrent prefill speed, and full assistant responses. Its lengths count
raw bytes. The Qwen and Gemma experiments use their own tokenizers.

[Growing Bit to 475M](pretrain/README.md) reduced test loss to 1.5304
bits per byte on a FineWeb-Edu subset. The 11M parent continued on the
same text reached 1.5749. Further [training on TinyStories](pretrain/README.md#what-changed-after-training-on-stories)
lowered story loss by 23.8% and raised FineWeb loss by 2.4%. The larger
checkpoint struggled in chat. The browser demo uses smaller dialogue weights.

## Try a local continuation

The [CPU generator](generate.py) trains the three-layer text model with seed 37.
It writes a Safetensors checkpoint and a training record with its digest in
`recurrent/local/`. These files stay outside Git. Training requires WikiText-2.
The browser demo and subsequent generation use the local weights offline.

```sh
python -m recurrent.generate --train --prompt "The history of " --bytes 192
python -m recurrent.generate --prompt "The river flows through " --temperature .8 --seed 37
python -m recurrent.export
```

Open `recurrent/local/try.html` in a browser. The [exporter](export.py) puts
the weights and [inference code](browser.js) in the same file. An optional [second tab](#try-the-two-modes-together) demonstrates a trained record reader. Anyone with
that file has the weights. Each run starts with empty memory. The browser
accepts up to 4,096 prompt bytes and 512 new bytes. Its next-byte display
shows probabilities before temperature scaling. Use **Repeated phrase** with
temperature zero to compare memory on and off. Greedy decoding often loops.
Sampled text resembles English but frequently loses grammar and meaning.
The model was trained on next-byte prediction and has no instruction tuning.

Open `recurrent/local/try.html#recall` to try **Follow a source**.
Edit an earlier code, keep the matching cue, and run it again. The
earlier text and cue together must fit within 4,096 bytes in this demo.
The [Python instructions](recall.md#reproduction) cover larger histories.

Choose **Multiple matches** for the new memory, **One adaptive match**
for a single-candidate update, **Original memory** for the original
hidden-state update, or **Off** to disable phrase reads. The first
prediction shows how many previous matches the mixture used and how
much probability it assigned to copying. Python also accepts `--mix`
for [fixed interpolation](#output-interpolation-on-the-cpu).
See [reproduction commands](scaling.md#reproduction) for the compiled
multiple-match predictor.
An [optional CPU evaluator](scaling.md#optional-cpu-evaluator) runs the
Python checkpoints with a local CBLAS build.

The two samplers have different random number generators. Use zero temperature
to compare greedy continuations. A local check compared all 256 next-byte
scores on six inputs with memory enabled and disabled. All twelve top choices
agreed with PyTorch. The maximum absolute logit difference was 0.000014
or less. Floating-point differences can still change a continuation.

## What the model can read

At each position, the [tree](memory.py) stores the last observed successor of the previous two, four and six bytes. For a prediction after byte $t$, the reader chooses the longest matching suffix whose previous end was $i<t$. The returned byte is at $i+1\le t$. Every read belongs to the same input sequence. A missing match contributes zero. Training learns embeddings for the returned value, a depth-dependent gate, the recurrence and the output distribution. The addressing rule is fixed.

The streaming reference uses a reversed trie with two bytes per edge. Each update traverses at most three edges in each direction. The batched implementation computes the same reads with stable sorts on three packed node addresses per byte. Equal addresses preserve time order. This takes linear storage and $O(n\log n)$ comparison-sort work. The online trie itself grows with the number of distinct contexts. It cannot use context beyond the six-byte address to resolve a collision. Lookup over four million bytes therefore differs from semantic reasoning across a document.

The reader adds a gated value embedding after the first block. Its weights are separate from the input and output embeddings. The recurrent block computes $h_t=f_t h_{t-1}+(1-f_t)v_t$, with elementwise retention $f_t$ in $[0.5,1]$ and an output gate. A parallel scan uses groups of 32 and a binary reduction of the group summaries. FP32 products inside a group are bounded below by $2^{-32}$. With fixed width and depth, this part has linear work. Recurrent state alone has constant size. Its implementation builds no query-by-key matrix.

## Relationship to prior work

The building blocks have precedents. [Feng et al.](https://arxiv.org/abs/2410.01201) study parallelizable gated recurrence. [Shareghi et al.](https://arxiv.org/abs/1608.04465) use suffix trees for language modelling. [Engram](https://arxiv.org/abs/2601.07372) uses learned n-gram embeddings. Here the reader retrieves a recently observed successor byte from the current input sequence and the model learns how to use it. We make no priority claim for recurrence, suffix retrieval or their combination. The goal is a controlled comparison on the same data and parameter budget.

## Matched controls

The primary runs use one NVIDIA L4 and PyTorch 2.9.1 with CUDA 12.8 and BF16 autocast. Each model has three blocks, width 96, a 256-byte vocabulary and untied input and output weights. The Transformer control uses causal scaled dot-product attention with three 32-dimensional heads and ordinary RoPE. The two controls without tree memory use wider feed-forward layers to spend the same parameter budget. The difference between the largest and smallest networks is 480 parameters, about 0.13%.

| Network | Parameters | Feed-forward width |
| --- | ---: | ---: |
| Recurrent | 361,152 | 232 |
| Recurrent with tree | 360,960 | 192 |
| Transformer | 360,864 | 232 |
| Transformer with tree | 360,672 | 192 |

The primary prose and retrieval tasks train separate models with seeds 37, 101 and 149, reversing model order for the second seed. A dedicated random generator supplies the same examples to each model within a seed. Logs include a digest of the first input batch. All models use AdamW, peak learning rate 0.003, a 5% warm-up, cosine decay, weight decay 0.05 and gradient clipping at 1.0. Results use the final optimizer step. Equal update counts and token budgets do not equalize runtime.

## Byte prediction in prose

We concatenate the raw text fields of each [WikiText-2 split](https://huggingface.co/datasets/Salesforce/wikitext) in order, encoding them as UTF-8. Each run uses 3,200 updates on batches of 32 random 256-byte training windows, or 26,214,400 next-byte targets. The [results](results/text.json) include split sizes and hashes. Evaluation resets state between disjoint windows and excludes the final incomplete window. The two lengths score 1,287,424 and 1,286,144 test bytes respectively. Bits per byte measure mean negative log probability in base two. Lower is better.

| Network | Mean training time | Validation at 256 | Test at 256 | Test at 2,048 | 2,048 without memory at test time |
| --- | ---: | ---: | ---: | ---: | ---: |
| Recurrent | 64.7 s | 1.9504 | 1.9869 | 1.9661 | 1.9661 |
| Recurrent with tree | 73.5 s | 1.9219 | **1.9467** | **1.8282** | 1.9869 |
| Transformer | 39.4 s | 2.0253 | 2.0607 | 4.7489 | 4.7489 |
| Transformer with tree | 48.2 s | 1.9882 | 2.0130 | 4.0804 | 4.8532 |

At the 256-byte training length, the recurrent model with tree memory scored 1.9453–1.9477 bits per byte across three seeds. Its test score was best in each seed. It took 52% longer to train than the Transformer with the same tree. At 2,048 bytes its next-byte accuracy was 63.58%, compared with 60.33% for the plain recurrence. The last column turns off the memory signal after training, leaving the parameters unchanged.

The 2,048-byte columns test extrapolation to eight times the training length. The initial Transformer runs used unscaled RoPE, and their losses rose sharply. We treat the 256-byte comparison as primary.

### Follow-up on extrapolation

After seeing the unscaled Transformer errors, we [reran the Transformer with tree memory](results/extrapolation.json) and tested three inference changes on the same weights for each seed. Its 256-byte and unscaled 2,048-byte scores reproduced the original records in all three seeds. The reader could search the whole current window in each case. A causal attention window of 256 bytes recovered most of the difference.

| Transformer with tree, 2,048-byte test | Bits per byte | Next-byte accuracy |
| --- | ---: | ---: |
| Unscaled, all visible positions | 4.0804 | 33.17% |
| Divide every frequency by eight | 4.4893 | 28.75% |
| Divide frequency pair $i$ by $8^{i/15}$ for $i=0,…,15$ | 3.1266 | 44.35% |
| Attend to the most recent 256 bytes including the current one | **1.8956** | **62.24%** |

The sliding-window configuration is the strongest tested Transformer reference for this length. This follow-up was motivated by test errors. A new dataset and a larger training budget would help assess whether the 0.0674 bit difference to the recurrent model generalizes.

### Continuous held-out text

A second follow-up scores all 1,287,655 next-byte targets in the test stream, including the final partial chunk. Each model receives identical bytes. We independently carry or reset its neural context and tree at 2,048-byte boundaries. The [recurrent model](results/continuous.json) can carry its hidden state across the entire stream. For the [Transformer](results/extrapolation.json) the retained condition recomputes 765 previous bytes to cover three layers of 256-byte causal windows. The overlap keeps the same tree reads and is excluded from scoring. RoPE positions restart in each overlapping segment, preserving relative distances in exact arithmetic. All configurations use a causal index and can only read earlier observations.

| Carry across boundaries | Recurrent with tree, bits per byte | Windowed Transformer with tree, bits per byte |
| --- | ---: | ---: |
| Neither | 1.8281 | 1.8955 |
| Neural context only | **1.8252** | **1.8931** |
| Tree only | 2.0400 | 2.0975 |
| Both | 2.0388 | 2.0968 |

**Keeping the trie across all chunks increased loss in both models.** Mean next-byte accuracy changed much less. Carrying the tree in addition to the neural context moved recurrent accuracy from 63.64% to 63.54% and Transformer accuracy from 62.29% to 62.78%. The six-byte contexts may repeat with different successors. The experiment does not establish that this memory improves unrestricted long-context language modelling.

As the tree grew, six-byte matches rose from 18.17% to 78.41% of target positions. A CPU [audit](extrapolation.py) independently replayed the 1,009,664 six-byte matches with a dictionary. Copying the previous successor was correct in 73.01% of cases when the previous context ended within 256 bytes, 69.41% at 257–2,048, 64.32% at 2,049–32,768 and 56.30% beyond 32,768. This association motivates testing whether read age helps calibration. It does not identify the cause of the loss increase.

### Keeping selected distant reads

The persistent-tree error motivated an [inference-only comparison](age.py). Each architecture repeats the three original training seeds. For every option the recurrent state or the Transformer's 256-byte attention window carries across scoring chunks as above. The persistent control keeps the original reader. The rolling control searches the last 2,048 **input bytes** at each prediction, including the current byte. Both the earlier address and its successor must fit. The reader falls back to shorter recent matches as needed. The tree stays active across scoring chunks.

The [opt-in rules](memory.py) allow an older match only if the rolling lookup has no six-byte hit. They interpolate the local reader update with the older successor's update, using the existing six-byte gate for the latter. Longer addresses require exact byte agreement. If both eight and sixteen bytes match, the sixteen-byte match wins. Training and the structured retrieval protocols continue to use the original reader.

We chose among three candidate rules separately for each architecture by mean validation loss on 1,144,247 targets per seed. The two controls remained fixed. Only the selected rule and the controls were evaluated on the 1,287,655 test targets. The earlier test results inspired the follow-up, so an independent corpus would be useful for replication.

Both models selected the same rule in the [three-seed comparison](results/age.json). It lowered continuous test loss relative to the rolling control by 0.0332 bits per byte for the recurrent model and 0.0381 for the Transformer. Both improved in all three seeds. The original persistent scores reproduced exactly. The table reports mean bits per byte. A dash marks a rule excluded by validation.

| Reader | Recurrent validation | Recurrent test | Transformer validation | Transformer test |
| --- | ---: | ---: | ---: | ---: |
| Persistent | 2.0444 | 2.0388 | 2.1032 | 2.0968 |
| Rolling 2,048 | 1.7841 | 1.7903 | 1.8500 | 1.8564 |
| 25% at six bytes | 1.7569 | — | 1.8177 | — |
| 50% at sixteen bytes | 1.7707 | — | 1.8355 | — |
| 25% at eight or 50% at sixteen | 1.7532 | **1.7571** | 1.8146 | **1.8183** |

The selected rule mixed in 375,671 eight-byte and 47,236 sixteen-byte reads, together covering 32.84% of test positions. The respective raw successor accuracies were 63.37% and 79.65%. The improvement over quarter-strength six-byte reads on validation was small, about 0.004 bits per byte or less.

| Reader | Recurrent accuracy | Seconds | Peak MB | Transformer accuracy | Seconds | Peak MB |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Persistent | 63.54% | 3.69 | 207.6 | 62.78% | 2.63 | 207.6 |
| Rolling 2,048 | 64.55% | 3.67 | 206.8 | 63.27% | 2.63 | 206.8 |
| 25% at eight or 50% at sixteen | 65.29% | 3.78 | 245.2 | 64.13% | 2.65 | 245.2 |

Test accuracy is the mean across seeds. Seconds are the median of one synchronized pass per seed on the L4, including index construction, logits and loss for every target. Peak MB is the maximum PyTorch allocation, including the corpus and all three trained models of one architecture. The rolling limit governs visibility. All methods sort the full split in memory. The selected rule cost an extra 38.4 MB of peak allocation relative to rolling, and the windowed Transformer was faster here. These timings measure teacher-forced scoring with the entire input available.

To opt in, pass `rolling(ids, window=2048, policy="phrase8_16")` from [memory.py](memory.py) as the reads argument to [segments](extrapolation.py), with `carry=True`.

## Associative retrieval

The [generator](data.py) assigns random values to five-symbol names. Training and testing use opposite parities of the sum of name symbols. A query requests the stored value $v$ or $(13v+7)\bmod 32$, with $v$ between 0 and 31. The model must emit the correct one of 256 bytes. The transformation has no fixed point, so always copying solves just the identity queries. The answer changes with the operation marker six bytes before the delimiter. Data generation places the **exact six-byte address** in both the assignment and the query, giving the tree a strong structural advantage.

Each 256-byte training example contains 24 writes and eight questions. Loss covers only the eight answers. A model sees 1,600 batches of 32 histories, or 409,600 targets. Held-out cases include random addresses, near matches that differ only in the first symbol, newer assignments overriding earlier ones and queries for the earliest records. We use 128 histories per case, length and seed. Prior answers in a history are teacher-forced. The last answer is excluded from the input. Responses from one history are correlated.

[Exact answers](results/recall.json) are pooled over 1,536 histories and 12,288 questions per length. These lengths include a one-byte final target that is withheld from the input.

| Method | 256 bytes | 2,048 bytes |
| --- | ---: | ---: |
| Always copy the retrieved byte | 6,148 | 6,141 |
| Recurrent | 1,189 | 449 |
| Recurrent with tree | **12,288** | **12,288** |
| Same weights with reads disabled | 392 | 347 |
| Transformer | 776 | 412 |
| Transformer with tree | **12,288** | 11,242 |
| Same weights with reads disabled | 396 | 398 |

The lookup found an exact six-byte match at every scored question. Both architectures learned to use the retrieved value at the training length. At 2,048 bytes, the Transformer with the tree missed 1,046 answers. A single seed accounted for 1,041 of those misses. These tasks favor exact matching. They do not test paraphrases, missing records or arbitrary reasoning.

## Timing

The timing probe asks one question about the first record in an otherwise longer list. One leading zero byte makes the actual input length match the reported byte count exactly. We time one history at a time with input IDs on the GPU, including construction of the complete memory index, all model blocks on every byte, output projection at the final position and greedy selection. Timing excludes input generation, model initialization and host transfers. The recurrent path uses segments of 32,768 bytes with state carried across them. The Transformer uses full causal attention, explicitly requesting FlashAttention above 8,192 bytes. GPU memory measures peak PyTorch allocations during the timed call.

Each length uses three synthetic questions, one per training seed. The [run log](results/recall.json) records one prediction per prompt and repeated timings of that same prediction. We take the median time per prompt and then the median of those three medians. There is one warm-up call and seven timed calls through 65,536 bytes, three timed calls above that length. Times are in milliseconds and parentheses show correct answers out of three.

| Input bytes | Recurrent | Recurrent with tree | Transformer | Transformer with tree |
| ---: | ---: | ---: | ---: | ---: |
| 256 | 4.15 (0) | 5.64 (3) | 2.90 (0) | 4.54 (3) |
| 2,048 | 5.44 (0) | 6.86 (3) | 2.92 (0) | 4.60 (3) |
| 8,192 | 6.22 (0) | 7.76 (3) | 2.90 (0) | 4.72 (3) |
| 65,536 | 14.02 (0) | 15.93 (3) | 59.80 (0) | 60.77 (2) |
| 262,144 | 54.18 (0) | 58.42 (3) | 881.20 (0) | 883.30 (1) |
| 4,000,000 | 818.04 (0) | 881.48 (3) | — | — |

The Transformer with the tree was faster on the three shorter lengths. At 262,144 bytes the ratio of median times favored recurrence with the same tree by **15.12×**. Peak GPU allocations there were 159.8 MB recurrent with tree and 680.7 MB Transformer with tree, using decimal units. At four million bytes the recurrent model with tree memory peaked at 477.1 MB and answered one copy and two transformed questions. There is no 4M dense timing. The 4M measurement applies to one-byte prediction on a 360,960-parameter model with exact record addresses. It cannot predict the response time or accuracy of Gemma or Qwen on four million text tokens.

### Independent L4 run

An [AWS g6.xlarge run](results/aws_s73.json) repeated the 1,600-step retrieval protocol with seed 73, PyTorch 2.12.1 and CUDA 13.0. We keep these times separate. At 2,048 bytes the recurrent model with the tree answered 4,096/4,096 correctly. The Transformer with the same tree answered 4,039/4,096. Both tree models answered the 262,144-byte timing question correctly. The recurrent model took 52.78 ms and the Transformer 888.12 ms, a 16.83× ratio. At 256 bytes the Transformer with the tree was faster at 2.84 ms compared with 3.68 ms. At 4,000,000 bytes the recurrent model with the tree answered the single question correctly in 0.827 s.

The [400-step pilot](results/pilot.json) used seed 17 to check training, data flow and the 4M-byte timing method. We exclude it from the main comparisons.

## Combining two retrieved values

The [follow-up](pairs.py) asks for the bitwise XOR of the low four bits of two stored values. The first query gets a fixed placeholder. The second query requires the answer in a distinct alphabet of 16 output bytes. The two keys appear eight bytes apart, even when the original assignments are much further away. This tests a learned operation on two explicitly named records. It does not require finding an unknown intermediate name.

We selected this experiment after the single-value pilot. Both training conditions use the same initialization and input stream for each architecture and seed. Each model has 32 extra training logits for two 16-class operand predictions from the same final state. Direct training minimizes next-byte loss alone. The second condition adds the mean of the two operand losses. Neither auxiliary prediction is supplied to the network or allowed to determine the output byte. All 256 byte logits compete at test time.

The [runs](results/pairs.json) use seeds 37 and 101 with separate random streams from the first recall test, 1,000 updates per model and four answers per training history. Each test length has 4,096 answers over two seeds and the same four held-out conditions.

| Architecture | Direct at 256 | Auxiliary at 256 | Direct at 2,048 | Auxiliary at 2,048 |
| --- | ---: | ---: | ---: | ---: |
| Recurrent | 254 | 247 | 240 | 249 |
| Recurrent with tree | 254 | **4,096** | 240 | **4,096** |
| Transformer | 254 | 276 | 240 | 232 |
| Transformer with tree | 256 | **4,096** | 256 | 2,864 |

The two models with tree memory learned the operation at the training length with auxiliary supervision. Disabling the recurrent model's reads at 2,048 bytes reduced its score from 4,096 to 238. A uniform guess among 16 possible answers has expected accuracy 6.25%. At 4,000,000 bytes the recurrent model with tree memory answered one of two questions after direct training and both after auxiliary training. With auxiliary training the two 4M predictions took 0.892 and 0.865 seconds, each the median of three timed calls. Two examples are too few to estimate reliability.

These scores concern structured retrieval and a known operation. The tree can always match the exact names. This task says little about paraphrases or semantic relationships.

## Output interpolation on the CPU

We trained a [separate CPU checkpoint](results/stream.json) with seed 37 in
FP32 using 3,200 batches of 32 × 256 bytes. Its training windows differ
from those in the CUDA runs. We kept the neural weights fixed throughout
this experiment.

The [online reader](stream.py) processes each new byte once and preserves
the three recurrent states between chunks. Its Python reference stores
addresses in dictionaries. The [optional C++ reader](reader.cpp) stores
a ring of four million original bytes, bucket heads and links to preceding
positions. It verifies the bytes at each candidate to resolve hash collisions.
The measured buffers total **44,030,736 bytes** per reader, excluding model
weights, allocator overhead and scratch space. Cloning a prefix duplicates
the buffers. A long collision chain can slow a lookup. Start a fresh reader
before its 32-bit stream position counter overflows.

For predictions with an eight- or sixteen-byte remote match and no local
six-byte hit, we compared the original output distribution with a mixture.
The mixture adds probability mass to the remembered successor byte, scaling
the model distribution by one minus that mass. We chose the mass separately
for each address length from eight options on validation text. The best
values were 10% for eight bytes and 35% for sixteen. These are separate
from the existing 25% and 50% hidden-state interpolation weights.

| Reader | Validation bits/byte | Test bits/byte | Correct test bytes |
| --- | ---: | ---: | ---: |
| Drop older phrases after 65,536 distinct addresses at each remote width | 1.7567 | 1.7619 | 839,391 |
| Keep the full stream | 1.7518 | 1.7567 | 841,151 |
| Full stream and selected output mixture | 1.7341 | 1.7362 | 846,115 |

The packed reader agreed with the batch implementation at every validation
and test position. The cap reduced test remote reads from 422,907 to
256,011. Output interpolation improved **4,964** next-byte predictions
on net over 1,287,655 test targets. This is a one-seed comparison with
teacher forcing. It does not measure answer quality or coherence.

### Generating four bytes after a four-million-byte history

The [paired evaluation](stream_eval.py) used the same CPU **text**
checkpoint. Each of three synthetic logs contained 24 station codes and
eight later updates. We processed all four million bytes, then forked a
fresh copy of the resulting state per question and method. The original
and mixed paths generated four bytes greedily with no digit constraints.
Every generated byte became the next input. A lookup control copied the
four bytes after the latest occurrence of the question's final 16 bytes,
abstaining if the address was absent.

| Method | Repeated wording | Of these, updated records | Reworded questions |
| --- | ---: | ---: | ---: |
| Text model with phrase memory | 0/72 | 0/24 | 0/72 |
| Same model with output interpolation | 46/72 | 17/24 | 0/72 |
| Literal suffix lookup | 72/72 | 24/24 | 0/72 |

All reworded prompts preserved the station ID but ended with a different
phrase. The literal method had no matching address. The experiment exposes
a matching failure and gives no evidence for general language understanding.
The three history preparation times were 13.60, 13.97 and 14.87 seconds
on one CPU thread. Timing covers index allocation and updates, all model
blocks and one output projection per 2,048-byte chunk. It excludes training,
prompt construction, branch copies and answers. These are bytes, and the
model has 360,960 parameters. The Qwen and Gemma token timings belong to
separate experiments.

A [follow-up with the same weights and histories](recall.md) tested
whether continuing to follow one previously verified match would help.
Marking where a repeated cue starts recovered all 72 literal answers,
including all 24 updates. It still got all 72 reworded questions wrong. When 120 identical bytes separate an identifier from its
value, the longer verified match also needs enough probability to win.
The separate [confidence experiment](recall.md#calibrating-a-single-question)
tests these factors and compares full literal search.

To repeat the CPU check after training, build the optional local library
with a C++17 compiler. Only load a trusted build. The normal Python generator
and HTML demo have no native reader dependency.

```sh
c++ -std=c++17 -O3 -fPIC -shared recurrent/reader.cpp -o recurrent/local/reader.so
RECURRENT_READER=recurrent/local/reader.so python -m pytest -q recurrent
python -m recurrent.stream_eval --write recurrent/local/stream.json
python -m recurrent.summarize recurrent/local/stream.json
```

## Learning which number a question asks for

[The record reader](roles.py) is a supervised classifier with a lookup table.
Its input contract gives it one complete record per line, two digit strings
per record and one ID per question. The encoder sees the same single `0`
marker in place of every number. After a line ends it pools the recurrent
features in three regions and at the two markers. Four linear outputs predict
the field and which of two numbers is the station ID. The table stores the
other number under the ID and predicted field, overwriting older assignments.
Questions query the table. This procedure copies stored values. The text
generator above still uses its original weights.

**Why a stronger control matters.** Filtering the three 4M-byte logs down to
their 32 two-number records let every method answer all 72 reworded questions.
Simply treating the first number as the key and keeping its last value also
worked. Those 72 answers tell us little about learning. The classifier only
processed the extracted records, so that score cannot measure end-to-end 4M
language modelling.

The harder test assigns **three codes to each station**. Identifiers and
codes are all distinct six-digit strings. Each list contains 96 records for
24 stations, including 24 updates. Half the templates name the code first.
Each of three lists gets 72 questions. On the [first panel](results/roles.json)
a linear head fitted to the frozen text encoder scored 157/216. Random
features with the same fitting procedure scored 140/216. A rule using
the first number as key scored 57/216. When both records and questions
used alternate field names the frozen reader fell to 80/216.

### Training the recurrent layers

After seeing the first panel we tested a fresh set of six record forms and
four question forms, with three new randomized lists. A second version changed
only the question's field word. We paired registry with registration, dispatch
with shipment and access with admission. These associations define this task.
Each test condition uses 216 answers but only 12 different question strings
after masking the digits. The two columns share the same correct values.

| Method on the fresh lists | Original terms | Alternate terms in questions |
| --- | ---: | ---: |
| Use first number as key and ignore field | 56/216 | 56/216 |
| Parser with the three original terms | 216/216 | 0/216 |
| Parser with all six terms | 216/216 | 216/216 |
| Frozen text encoder and fitted head | 128/216 | 88/216 |
| Recurrent classifier from scratch | 186, 170, 181 | 104, 98, 95 |
| Fine-tune the text encoder | 216, 216, 203 | 103, 111, 82 |
| Fine-tune with alternate terms | 189, 216, 216 | 189, 216, 216 |

The final three rows give counts out of 216 for seeds 37, 101 and 149 on the
same questions. Training on alternate terms lifted the mean on reworded
questions from 45.7% to 95.8%. Original-term accuracy fell from 98.0% to
95.8%. The alternate words appeared in supervised training. The parser with
the same vocabulary was perfect. This is evidence for learning a restricted
record format, with no demonstrated advantage over rules or transfer to
arbitrary questions.

The frozen comparison selects a ridge penalty using 36 validation lines.
The trainable classifier drops the phrase reader and next-byte head and
updates 303,936 parameters. Fine-tuning begins from the same CPU language
checkpoint for all seeds. Each condition uses 180 training lines, 160 AdamW
steps of 24 lines, learning rate 0.0015 and gradient clipping at 1.0. Mini-batch
indices match within a seed. In the last condition 90 lines replace a field
word. Every ten steps we select by joint field and order accuracy on the
same validation split, breaking ties by loss. No test template occurs in
training after normalization.

### Matched recurrent and Transformer classifiers

We repeated the fresh comparison with [three-block encoders](model.py),
first from scratch and then after WikiText training. Both predict field and number order from the same
five pooled features and store values in the same table. The Transformer
uses full causal attention within each complete line. The recurrent model
has 303,936 trainable parameters and the Transformer has 303,648. The
initial classification heads, minibatch indices, optimizer, validation rule
and update count match within each seed.

| Training terms | Encoder | Original questions | Renamed questions |
| --- | --- | ---: | ---: |
| Original only | Recurrent | 186, 170, 181 (82.9%) | 104, 98, 95 (45.8%) |
| Original only | Transformer | 175, 91, 56 (49.7%) | 92, 57, 54 (31.3%) |
| Both | Recurrent | 184, 125, 115 (65.4%) | 184, 139, 115 (67.6%) |
| Both | Transformer | 145, 123, 92 (55.6%) | 145, 123, 91 (55.4%) |

Every count is out of the same 216 questions, with the three-seed mean in
parentheses. Recurrence scored higher from scratch on these synthetic
sentences. Some scores vary substantially across seeds. Both models used
a common recipe, with no separate optimizer search for either.

We then repeated the comparison using **one pretrained checkpoint per
architecture**. Both CPU runs used seed 37, the same WikiText-2 splits,
the same window generator seed and 26,214,400 next-byte targets. Training
records match on the first input batch digest and training budget. The
recurrent and Transformer language models had 360,960 and 360,672 parameters.
We removed each model's memory reader and output projection before fitting
the station classifier. We used the same three fine-tuning seeds as above.

| Training terms | Pretrained encoder | Original questions | Renamed questions |
| --- | --- | ---: | ---: |
| Original only | Recurrent | 216, 216, 203 (98.0%) | 103, 111, 82 (45.7%) |
| Original only | Transformer | 192, 216, 189 (92.1%) | 144, 161, 88 (60.6%) |
| Both | Recurrent | 189, 216, 216 (95.8%) | 189, 216, 216 (95.8%) |
| Both | Transformer | 201, 197, 216 (94.8%) | 201, 197, 216 (94.8%) |

Without exposure to the alternate terms during task training, the pretrained
Transformer transferred better on the renamed questions in all three seeds.
With both vocabularies, the recurrent reader's mean lead was 1.08 percentage
points. The individual gaps were −12, +19 and 0 answers out of 216. Vocabulary
coverage mattered more than that mean difference. The lists and sentence
forms were reused across comparisons. These small tests establish no general
architecture advantage. The parser given both vocabularies still wins.

### Try the two modes together

After training the [local generator](#try-a-local-continuation), the following
commands run the CPU comparison and add a **Record reader** tab. The
demo uses the first seed, which scored 189/216 on both fresh conditions.
Try changing the last code, selecting a different field or asking about an
absent station. The panel on the right shows the model's predicted keys.
Unsupported field names may select an unrelated known field.

```sh
python -m recurrent.roles --write recurrent/local/roles.json --save recurrent/local/roles37.safetensors --train-control recurrent/local/control37.safetensors
python -m recurrent.export --reader recurrent/local/roles37.safetensors
python -m recurrent.summarize recurrent/local/roles.json
```

Omit `--train-control` to skip the separate Transformer pretraining and six
dependent runs. Use `--control recurrent/local/control37.safetensors` to reuse
its checkpoint. A repeat can omit `--save` to leave existing demo weights in
place. Pretraining and fine-tuning here only use local CPU resources.

### Transferring unfamiliar field names

The [transfer experiment](transfer.py) keeps the classifier, numeric memory and
all writes fixed. It learns which whole words occur with just one label in
the 180 training lines. On questions containing one of those words it returns
the original answer. For other questions, it compares unfamiliar words with
the names learned from training. The text model gets an isolated space followed
by the word, with tree reads disabled. Its representation concatenates two
unit vectors, the hidden state after the first letter and the mean hidden
state over all bytes including the space. Normalize the concatenation.

For each candidate word $w$ and training name $f$, score
$v_w^\top(v_f-\bar v)$ where $\bar v$ is the mean vector of training words
shared by multiple labels. This discounts common words. Take the field of the
highest-scoring pair. If there are no candidates, use the original reader.
The new path reuses the frozen language model. It adds per-word encoder work
and requires access to both the language model and the trained reader.

[Paired results](results/transfer.json) give mean end-to-end accuracy over the
same three reader seeds. The field names used in questions were withheld from
supervised training. They can occur in ordinary text pretraining.

| Question set | Questions per seed | Distinct masked forms | Original | Letters only | Random encoder | First state | Mean state | Both states | External GloVe |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Familiar fields | 216 | 12 | 98.0% | 98.0% | 98.0% | 98.0% | 98.0% | **98.0%** | 98.0% |
| Three alternate names | 216 | 12 | 45.7% | 73.0% | 66.4% | 75.3% | 65.7% | **89.2%** | 98.0% |
| Same alternate names in four new templates | 864 | 12 | 51.9% | 72.8% | 72.8% | 63.8% | 65.8% | **79.9%** | 96.6% |
| Nine other names with different initials | 2,592 | 36 | 35.1% | 38.5% | 32.6% | 29.9% | 30.7% | **27.9%** | 63.6% |

The first alternate panel was used for development. We explored spelling
augmentation, ridge classifiers and several word representations on it.
The selected approach gained 283 correct answers and lost one across the
three runs, going from 296 to 578 correct out of 648 decisions. Each run
uses the same 216 questions. The two new panels use three different histories
and ask every template at every station. Repeated IDs and training seeds do
not add independent evidence for how well a new synonym will work.

**Which word actually drove the answer?** In the first panel the byte encoder
selected the intended word and the right field in only eight of the twelve
masked questions. A word such as `number` could select the right field by
coincidence. We added a stricter check after seeing those cases. It requires
the method to select the intended field word, classify it correctly and
return the right code. Test labels enter this check after prediction.
The original classifier has no explicit word selection to audit.

| Questions across three reader seeds | Correct code, byte encoder | All three checks, byte encoder | All three, letters only | All three, GloVe |
| --- | ---: | ---: | ---: | ---: |
| Three alternate names | 578/648 | **419/648 (64.7%)** | 428/648 (66.0%) | 602/648 (92.9%) |
| New phrasings | 79.9% | 1,640/2,592 (63.3%) | 1,454/2,592 (56.1%) | 2,504/2,592 (96.6%) |
| Different initials | 27.9% | 209/7,776 (2.7%) | 842/7,776 (10.8%) | 4,948/7,776 (63.6%) |

On the first panel, spelling alone passes the stricter check more often
than the frozen encoder. On the different-initials panel the encoder picks
the right word and field in just one of 36 forms. These measurements give
little evidence for general synonym understanding from byte pretraining.

All familiar outputs match by digest, including incorrect predictions. The
reader trained with aliases also retains its original outputs on both
old panels (95.8%). The matched Transformer goes from 60.6% to 70.8%
on alternate names with the same transfer rule. It reaches 81.5% on new
phrasings and 27.4% on different initials. The spelling shortcut matters.
Both models can lose accuracy when it fails. This experiment concerns a
supervised three-field lookup. The four-million-byte generative probe
and next-byte model are unchanged.

The entire WikiText-2 training split contains only eight occurrences
of “registry”, six of “dispatch” and seven of “shipment”. “Consignment”
never occurs. These are case-insensitive whole words under the same
ASCII word rule as the transfer experiment. Repeating training windows
cannot add missing examples of those meanings.

The last column uses a separate vocabulary from
[GloVe](https://nlp.stanford.edu/projects/glove/) trained on six billion
tokens. It replaces the isolated word representation, keeping the classifier,
background subtraction and number storage unchanged. The unsupervised
external data helps when spelling is misleading. These vectors are optional
and excluded from the neural-only measurements and repository.

Run with the two original CPU checkpoints. Omit the download and
the `--vectors` argument to use only local models.

```sh
curl -fL https://github.com/piskvorky/gensim-data/releases/download/glove-wiki-gigaword-100/glove-wiki-gigaword-100.gz -o recurrent/local/glove-wiki-gigaword-100.gz
python -m recurrent.transfer --control recurrent/local/control37.safetensors \
  --vectors recurrent/local/glove-wiki-gigaword-100.gz --write recurrent/local/transfer.json \
  --save recurrent/local/base37.safetensors
python -m recurrent.summarize recurrent/local/transfer.json
python -m recurrent.export --reader recurrent/local/base37.safetensors --vocabulary known \
  --vectors recurrent/local/glove-wiki-gigaword-100.gz --output recurrent/local/try-transfer.html
```

The export runs offline and shows the selected word for each method. When
included, the external vectors are projected onto the three training fields
before export. The browser defaults to that external control. Select the byte
model to see the local model's answer. The file contains the model weights
and optional projected vocabulary. Use an unused path with `--save`.

## Reproduction

From the repository root, CPU tests and report checks need no network. Training jobs incur cloud charges. Each [Modal entry point](modal_run.py) requests one L4, two CPUs and 12 GiB of host RAM, with a single container, no retries and a hard timeout.

```sh
python -m pytest -q recurrent
python -m recurrent.summarize recurrent/results/*.json
modal run --detach --write-result /tmp/prose.json recurrent/modal_run.py::text
modal run --detach --write-result /tmp/recall.json recurrent/modal_run.py::synthetic
modal run --detach --write-result /tmp/pairs.json recurrent/modal_run.py::pairs
modal run --detach --write-result /tmp/positions.json recurrent/modal_run.py::extrapolation
modal run --detach --write-result /tmp/continuous.json recurrent/modal_run.py::continuous
modal run --detach --write-result /tmp/age.json recurrent/modal_run.py::age
```

For a local PyTorch installation the same [runner](run.py) accepts CPU or CUDA. Training on prose also requires the datasets package. The following command is a shorter smoke run.

```sh
python -m recurrent.run --task recall --seeds 73 --steps 100 --width 64 --layers 2 --length 128 --batch 8 --write /tmp/check.json
```

For a CPU check of successor matches by age, run `python -m recurrent.extrapolation`. This reads the public WikiText-2 dataset and downloads it if needed.

The [tests](test_recurrent.py) check the batched trie against sequential updates, recurrence values and gradients against a serial loop, prefix invariance under future mutations, agreement between streaming and batched inference, training gradients, label placement, parameter budgets and malformed result rejection.

### Does a larger encoder understand more alternate names?

[Ten frozen encoders](results/transfer_scale.json) used the same training
windows, fixed supervised readers, original writes and isolated-word rule.
All familiar answers matched the originals. The table compares correct
codes with the stricter requirement that the selected word and field also
be right. These encoders receive no earlier questions or external vectors.

| Encoder | Alternate names, code / strict | New phrasings, code / strict | Different initials, code / strict |
|---|---:|---:|---:|
| 361K ordinary | 89.2 / 64.7% | 79.9 / 63.3% | 27.9 / 2.7% |
| 361K normalized | 71.6 / 64.7% | 79.9 / 63.3% | 27.8 / 2.7% |
| 361K rotation | 89.2 / 64.7% | 88.3 / 63.3% | 36.1 / 8.2% |
| 361K sensitivity | 71.6 / 64.7% | 79.9 / 63.3% | 27.9 / 2.7% |
| 361K retuned | 81.8 / 64.7% | 88.3 / 63.3% | 35.4 / 5.4% |
| 11M ordinary | 71.6 / 64.7% | 79.9 / 63.3% | 32.5 / 5.3% |
| 11M two lengths | 71.6 / 64.7% | 79.9 / 63.3% | 30.3 / 5.3% |
| 11M signed | 81.8 / 64.7% | 79.9 / 63.3% | 30.5 / 2.7% |
| 11M two-rate | 71.6 / 64.7% | 79.9 / 63.3% | 27.9 / 2.7% |
| 100M two-rate | 81.8 / 64.7% | 88.3 / 63.3% | 30.0 / 0.0% |

All ten got 419/648 strictly correct on the three alternate names and
1,640/2,592 on new phrasings. A correct code can result from a different
word selecting the right field. Scaling the encoder on this much text
did not solve that attribution problem. The [online comparison](frames.md)
adds preceding question text and a separate agreement rule.

```sh
python -m recurrent.transfer --encoders recurrent/local/wiki11m.safetensors \
  recurrent/local/readout-boundary.safetensors recurrent/local/readout-signed.safetensors \
  recurrent/local/rate11m.safetensors recurrent/local/rate100m.safetensors \
  recurrent/local/lattice.safetensors recurrent/local/normalized.safetensors \
  recurrent/local/sensitivity.safetensors recurrent/local/retuned.safetensors \
  --write recurrent/local/transfer_scale.json
```
