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
