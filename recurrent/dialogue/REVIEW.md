# Can Bit correct a false claim in a follow-up?

[Bit after the paired lessons](PAIRED.md) could explain why Earth is
nearly spherical. When the next question assumed Earth was flat, the
model sometimes switched topics to ice. All three small models struggled
to correct that assumption. After [additional training](review.py), all
three rejected it and stayed on topic in the same two-turn check.

The topics and answers were deliberately taught. Nothing in the chat
runtime looks for particular questions or supplies the answers. The
web demo uses the same prediction code as the earlier dialogue model.

## Matched lessons

Each model received 3,200 more examples in 400 updates. Opposite claims
share a subject, style and optional preceding turn. Training also mixes
comparisons in both directions and examples from the original lessons.
All three training runs used the same batch digest. The two byte controls start from
their 8,000-update checkpoints and run on the Apple GPU. Bit starts from
18,000 updates and runs on two CPU threads in this stage. No timing or
equal-compute claim follows from those runs.

[Evaluation](check_review.py) uses the same new framing for twelve pairs
of factual claims, one true and one false in each. A polarity pass requires
that the free replies start with the correct affirmative and negative
answers. An exact pass additionally requires the entire taught explanation
both times. Equivalent phrasing can fail. Neither score gives credit for a
previously unknown fact.

| Checkpoint | Both polarities / 12 | Both full replies / 12 | Mixed comparisons / 24 |
| --- | ---: | ---: | ---: |
| Transformer after review | 10 | 5 | 0 |
| Recurrent byte model after review | 8 | 6 | 0 |
| Bit after review | 1 | 0 | 0 |
| Bit after 220 extra steps | 12 | 12 | 0 |
| Bit with the two review checkpoints averaged | 9 | 9 | 0 |

The extra stage varies how the question is phrased **after** the claim.
It uses three pairs per batch, two replay examples and up to 128 target
positions per example. It puts a weight of 12 on the first response byte
of a claim. Only Bit received these additional 1,760 examples. The failed
indirect question style informed the change. These are development results.
None of the five evaluation frames appeared verbatim in the added claim
pairs. The additional steps did not fix the comparison task.

## What transfers?

The next test compares the conditional log probabilities of the initial
letters Y and N. For Bit this sums all eight log probabilities on each
path. This forced choice can be right even when the model would start
with a different letter. Each score counts pairs with both decisions
right. The five styles separately probe a direct question, a classmate's
claim, a statement followed by a request for confirmation, a guidebook
claim and a short follow-up.

| Model | Direct | Classmate | Confirmation | Guidebook | Follow-up | Taught / 60 | Other subjects / 60 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Transformer after review | 11 | 10 | 0 | 8 | 2 | 31 | 15 |
| Recurrent byte model after review | 12 | 8 | 0 | 11 | 0 | 31 | 9 |
| Bit after review | 12 | 1 | 0 | 4 | 2 | 19 | 7 |
| Bit after extra steps | 12 | 12 | 4 | 12 | 12 | 52 | 21 |
| Bit with averaged weights | 12 | 9 | 2 | 11 | 8 | 42 | 16 |

The other twelve subjects were outside the authored correction examples
and may occur in earlier broad training. Even the strongest variant
only got 21/60 on these. Reusing the same subjects in multiple frames
makes these outcomes dependent. See the [paired log probabilities and
per-example indicators](../results/bit/review.json).

## Dialogue trade-offs

| Bit checkpoint | Everyday answer bits/byte | SmolTalk answer bits/byte |
| --- | ---: | ---: |
| After review | 1.4532 | 1.0941 |
| After extra steps | 1.5347 | 1.1005 |
| Averaged | 1.4922 | 1.0967 |

Lower is better. We tested all 14,145 bytes of the Everyday split and
the first 131,072 bytes of the public SmolTalk split, scoring only
assistant targets with copy feedback disabled. The extra stage hurt
both results and produced a garbled reply to a familiar greeting. The
demo averages consecutive reviewed checkpoints equally. This recovered
a coherent greeting while keeping the Earth correction. The choice used
these development observations, including trials that mixed in the
older lesson checkpoint. The average still trails the first reviewed
checkpoint on ordinary dialogue loss. Each artifact remains separate
from [document pretraining](../pretrain/README.md).

## Reproduce

Use the [earlier lesson checkpoints](PAIRED.md#reproduce) in a directory
named `parent` with matching JSON and safetensors files for each model.
The public evaluation files are from the same dialogue data preparation.
The commands match the devices used for these stages.
Changing to CPU or CUDA can change training.

```sh
python -m recurrent.dialogue.review parent/attn.safetensors review/attn --device mps
python -m recurrent.dialogue.review parent/scan.safetensors review/scan --device mps
python -m recurrent.dialogue.review parent/bit.safetensors review/bit
python -m recurrent.dialogue.review review/bit.safetensors extra/bit --postpone --device mps --steps 220 --lr .000028 --seed 3107
python -m recurrent.dialogue.review review/bit.safetensors demo/bit --midpoint extra/bit.safetensors
python -m recurrent.dialogue.check_review base review/scores review/attn.safetensors review/scan.safetensors review/bit.safetensors
python -m recurrent.dialogue.check_review base extra/scores extra/bit.safetensors
python -m recurrent.dialogue.check_review base demo/scores demo/bit.safetensors
python -m recurrent.dialogue.export --checkpoint demo/bit.safetensors --output bit-claims.html --simd
```
