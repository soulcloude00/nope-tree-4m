# Bit on unlabeled text

The 475,125,000-parameter model improved held-out FineWeb-Edu compression from
1.8441 to **1.5304 bits per byte**. Continuing the 11M parent on the same
examples reached 1.5749. The larger model reduced the final loss by 2.8%
relative to that smaller run. It needed much more computation.

The closest architectural comparison is between the two **byte models**.
The recurrent model finished 0.0131 bits per byte ahead on this test, having
started 0.4951 ahead. In the [earlier reasoning test](../dialogue/PAIRED.md)
the Transformer generated both correct answers on 87/120 new pairs and the
recurrent model on 36/120. Neither result establishes an overall winner.

## Matched TinyStories experiment

**Decision.** Does changing the sequence mixer from causal attention to
the two-anchor recurrence help when the starting weights and examples
match? This is the primary architectural comparison. The earlier 11M
comparison starts from different trained models. A larger Bit checkpoint
or a better chat score cannot settle this question.

We fixed the interpretation during the first training run, before any
of these runs had produced evaluation scores. A consistent advantage
means lower test bits per byte **and** more correct continuation pairs
for the same model at each of the three seeds. Ties and mixed directions
remain visible. We will not select a seed, combine the two outcomes into
one score or treat the three repeats of each passage as independent data.
This is a small screening experiment. Even a clear result is local to this
model size, training recipe and corpus.

[Training](scratch.py) starts from random weights. At a given seed the two
byte models have identical input and output tables, identical projection
matrices and feed-forward weights. We compare their initial weight hashes.
The recurrent model has 288 additional learned decay biases. No tree
lookup is used. The Transformer uses causal attention with RoPE. Both
have three blocks of width 96. We use seeds 37, 101 and 149, rotating
training order across seeds. A third arm initializes the binary output
model from the **untrained** recurrent weights and the first training
batch. It uses a smaller optimizer step on the two Walsh projections.
This arm measures the effect of a broader change and is reported separately.

Each run uses the same first 4,096 sampled 512-byte story windows as the
475M continuation, split into halves. There are 1,024 updates with eight
256-byte windows each and 2,097,152 total targets. No replay or earlier
training is included. All models use the same AdamW schedule, gradient
clipping and final step. Validation and test each cover 262,144 targets
at the training length. Timings on a shared local machine are diagnostic.

[Continuation matching](continuity.py) takes 112 distinct passages from
the held-out story stream. Each cut follows a period and a space before
a capital letter. With two 96-byte prefixes A and B and their true
64-byte continuations x and y, a pair is correct if

```text
log P(x | A) + log P(y | B) > log P(y | A) + log P(x | B).
```

Each side scores the same endings once, so an unconditional preference
for a more common ending cancels. Ties count as misses. Seed 871 fixes
the passages and pairing for every model. This checks local continuity.
Surface cues can help. It does not establish free story generation,
factual knowledge, reasoning or a reliable chat interface.

## FineWeb-Edu

Each run used the same 115,712 windows, the same target bytes in the same
order and no phrase memory. We evaluated the rounded weights on 524,288
validation bytes and another 524,288 test bytes from different documents.
Lower scores are better. [Run records and hashes](../results/bit/pretrain.json)
include the exact update order digest and training curves.

| Starting checkpoint | Trainable parameters | Initial test | Final validation | Final test |
| --- | ---: | ---: | ---: | ---: |
| Byte Transformer | 10,752,512 | 2.5040 | 1.6494 | 1.6623 |
| Recurrent byte model | 10,754,560 | 2.0089 | 1.6446 | 1.6493 |
| Bit | 10,760,960 | 1.8440 | 1.5703 | 1.5749 |
| Bit grown to 475M | 472,745,728 | 1.8441 | 1.5240 | 1.5304 |

The byte models used four layers, width 512 and 8,000 updates from the
[paired dialogue study](../dialogue/PAIRED.md). Both start from earlier
WikiText training. Bit uses the 18,000-update dialogue checkpoint and has
more prior training. The two Bit runs share this starting point but differ
in parameter count, initialization and learning rates. There is no matched
475M Transformer in this experiment.

The small Transformer, recurrent byte model and Bit took 34.46, 30.91 and
35.00 seconds for their training loops on a single RTX PRO 6000 Blackwell.
These are single sequential timings including startup effects. They exclude
the final evaluation. The large model spent 898.71 seconds on initialization,
checks, training and evaluation combined. Its training trace includes
intermediate validation. Training time is distinct from time to answer a
message. No speed ratio for chat follows from this test.

### How stable is the small-model lead?

We [rescored both controls](paired.py) on CPU in FP32 with the same saved
weights. Each column uses 1,024 consecutive 512-byte windows. The
[paired results](../results/bit/paired-audit.json) keep the means and
correct-byte counts in blocks of eight windows. The intervals below
resample contiguous blocks of 16 paired windows 10,000 times, with seed
113. Negative differences favor the recurrent model.

| Split | Transformer | Recurrent | Difference in bits per byte | 95% bootstrap interval | Correct bytes, recurrent minus Transformer |
| --- | ---: | ---: | ---: | ---: | ---: |
| Validation | 1.64929 | 1.64452 | −0.00477 | [−0.01373, +0.00499] | −514 |
| Test | 1.66223 | 1.64916 | −0.01306 | [−0.01966, −0.00621] | +249 |

On test the recurrent model scored better in 48 of 64 blocks. Increasing
the block size to 64 windows gives a test interval of [−0.02047, −0.00627].
The validation interval contains zero at all four block sizes. The test
gain in top-choice accuracy was only 0.047 percentage points. Both models
got about 65% of the bytes right. The intervals describe variation across
this particular text. They omit training-seed variation and dependence
across blocks. One long document can extend across several blocks.

### What the model saw

The [dataset loader](data.py) pins a [FineWeb-Edu](https://huggingface.co/datasets/HuggingFaceFW/fineweb-edu)
shard and its SHA-256. It strips surrounding whitespace, discards very short
documents and reserved role bytes, removes byte-identical documents and
assigns each document by hash to one split. Each split stops at its byte
budget, which can cut its last document. Near-duplicates can survive.
The 128 MiB training pool contains material from 27,032 documents.
The run sampled 59,244,544 distinct target positions, about 44% of the pool.
Input windows start with one context byte. Each subsequent 512-byte block
is predicted independently of prior windows. Shuffling uses seed 1427.

Bit made 473,956,352 binary decisions. These do not represent that many
independent language tokens. [Counting](equivalent.py) the same target
positions with two external tokenizers gave the following totals.

| Tokenizer | Tokens without extra framing |
| --- | ---: |
| Qwen2.5-7B-Instruct | 12,903,032 |
| SmolLM2-135M-Instruct | 13,195,026 |

Counting uses separate UTF-8 decodes per window. 1,128 windows contained
a replacement character after decoding, including truncated characters
at the cuts. A contiguous subword training run would have a different
token count. The model trains on the original bytes. There is no tokenizer
in its inference path.

Validation loss declined from 1.6658 after 500 steps to 1.5691 after
2,000 and 1.5240 after 3,616. At this data budget, we cannot infer a
capacity limit or estimate quality after a full pretraining run. The test
set was measured at the beginning and the end. Further work should use
a fresh test set before making claims about future variants.

## Growth and prediction

[Growth](grow.py) expands each of four blocks from 512 to 1,536 channels
and places the originals at depths 0, 5, 10 and 15. Each incoming weight
is divided among three copies. Random changes whose sum is zero across
those copies break symmetry while preserving the original output.
Replication respects the separate value, retention and gate axes.
The other sixteen residual blocks start as identity functions because
their final projections are zero. All learned readout statistics and the
turn register expand with the same convention. This adapts ideas from
[Net2Net](https://arxiv.org/abs/1511.05641) and earlier work on
[growing language models](https://arxiv.org/abs/2303.00980).

On short FP32 checks, the relative error in next-bit logits was
4.37 × 10⁻⁷, with no sign changes in 1,896 decisions. Mixed precision
does change predictions slightly. The training objective uses ordinary
text only. It bypasses the question projection and freezes the turn and
copy parameters. Updates to the shared backbone can still change dialogue.

The recurrent network updates once per eight bits and has no attention
or embedding table. During training, a parallel implementation expands
the 256 possible input frames and the 255 conditional prefixes. A path
of eight Bernoulli decisions gives a normalized probability for the next
byte. [Generation](sample.py) can choose the more likely next bit eight
times, or score all paths and choose the most likely complete byte with
`--joint`. The two decisions can disagree. Both use the same weights.

## What changed after training on stories?

We continued the 475M checkpoint on [TinyStories](https://huggingface.co/datasets/roneneldan/TinyStories),
a collection of short synthetic stories designed for experiments with
[small language models](https://arxiv.org/abs/2305.07759). The loader uses
the first training shard at the revision in the
[run record](../results/bit/stories.json). It partitions documents by hash
as above. The local validation and test portions include 282 and 297
documents respectively. These are our splits of the training shard.

[Continuation training](continue_raw.py) changed the last two blocks,
final normalization and prediction projection. That exposed 47,590,144
parameters to the optimizer and left the other 18 blocks frozen. Each of
800 updates saw 24 new story windows and eight replayed FineWeb windows.
The replay positions were sampled from the exact original training order.
The checkpoint still has 475,125,000 parameters when the new layers
replace their predecessors.

| Text | Validation before | Validation after | Test before | Test after | Relative test change |
| --- | ---: | ---: | ---: | ---: | ---: |
| TinyStories | 1.6548 | 1.2554 | 1.6332 | 1.2443 | −23.81% |
| FineWeb-Edu | 1.5240 | 1.5595 | 1.5304 | 1.5673 | +2.41% |

The two 475M stages processed 72,351,744 target bytes, including
9,830,400 fresh story bytes and 3,276,800 replayed bytes. Excluding replay,
the two sets of sampled positions correspond to 15,243,737 Qwen tokens or
15,649,398 SmolLM tokens under the window counting method above. The
smaller parent already had training before expansion. These counts cover
only the two later stages. On the first 1,024 sampled FineWeb training
windows the pre-story checkpoint scored 1.5009, compared with 1.5304 on
test. The small gap and declining validation loss suggest more training
could help. They cannot predict how far the model will improve.

### Can it hold a conversation?

We tested the plain FineWeb checkpoint through the original
[dialogue loop](../dialogue/chat.py) before applying the story update.
Every reply in a five-turn greedy conversation reached the 96-byte
limit. The model greeted the user correctly, then switched to talking
about colors. It answered the question about Earth's shape with a
sentence about green light. The original dialogue parameters were frozen
during document training, but the features they depend on still changed.

The [same record](../results/bit/stories.json) includes all eight plain
completion prompts, before and after story training. We sampled up to
160 bytes per prompt at a per-bit temperature of 0.8. Each stream used
seed 37 plus its zero-based index. A story about Tom losing his red ball
switched to white rabbits. Neither checkpoint supplied Paris after
“The capital of France is”. These small qualitative probes illustrate
why lower prediction loss alone is insufficient evidence of coherent
generation, factual knowledge or reliable chat.

## Reproduce

Start with the [paired dialogue checkpoints](../dialogue/PAIRED.md#reproduce).
Copy their weights and matching JSON records into a local directory as
`parent/bit` (18,000 steps), `parent/attn` and `parent/scan` (8,000 each).
Use PyTorch, Triton, safetensors, NumPy and PyArrow. Token counts also
require the external tokenizer JSON and the tokenizers library. Keep
datasets and weights outside source control.

```sh
python -m recurrent.pretrain.data fineweb
python -m recurrent.pretrain.train --initial parent/bit.safetensors --corpus fineweb --output run --plan 3616 --seconds 2400
python -m recurrent.pretrain.compare --reference run/raw.json --corpus fineweb --controls parent --binary parent/bit.safetensors --output run
python -m recurrent.pretrain.paired run fineweb paired-audit.json
python -m recurrent.pretrain.equivalent fineweb/train.bin run/raw.json /path/to/tokenizer.json
python -m recurrent.pretrain.sample run/raw.safetensors --prompt 'A seed fell into the soil.' --joint
```

The first run used an adaptive time budget of 928 seconds and planned
3,616 updates after step 25. The reproduction command keeps the
8,192-step initial learning rate schedule through step 25, then sets the
plan to the recorded count. The timer can shorten training on slower hardware.
Check the completed step count and the order digest before comparing.
Training uses CUDA. The evaluation and sampling commands work on CPU.
The saved checkpoints contain BF16 weights and no optimizer state.

To repeat the continuation, keep both the original weights and their
JSON metadata. The dialogue command below runs one conversation. Plain
completion prompts are independent.

```sh
python -m recurrent.pretrain.data stories --source stories --train 67108864 --evaluation 262144
python -m recurrent.pretrain.continue_raw --initial run/raw.safetensors --corpus fineweb --extra stories --output run/delta --steps 800 --depth 2
python -m recurrent.pretrain.equivalent stories/train.bin run/delta.json /path/to/tokenizer.json
python -m recurrent.pretrain.scratch stories run/delta.json run/scratch
python -m recurrent.pretrain.sample run/raw.safetensors --delta run/delta.safetensors --prompt 'A farmer planted a seed in the garden. After a week,' --limit 160 --seed 38 --temperature .8
python -m recurrent.pretrain.sample run/raw.safetensors --threads 2 --chat --limit 96 --prompt 'hi' --prompt 'what are you' --prompt 'why is the world round' --prompt 'why is the earth flat' --prompt 'What is 7 + 5?'
```
