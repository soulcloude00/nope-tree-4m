# Can a changed premise reverse the model's answer?

On the [new questions](generalize.py), the matched Transformer generated
both answers correctly on 87/120 pairs. The two-anchor recurrent model
did so on 36/120. The recurrent model achieved lower held-out response
loss on both public dialogue splits. The more extensively trained Bit
reached 89/120, with a different starting point and longer training.

[Results](../results/bit/paired.json) include every success indicator,
checkpoint hashes, input checks, training traces and the rounded GPU
dialogue summaries retained from scoring. A null marks an unavailable
summary. Checkpoint files and conversation text stay local.

## Comparisons

The byte models started from the [same-seed WikiText study](../gpu/README.md).
The Transformer uses causal self-attention with RoPE. The recurrent model
uses the two-anchor read. Both disable the phrase reader, including during
evaluation. They have 10,752,512 and 10,754,560 trainable parameters
respectively. They saw the same batch schedule at seed 971. We verified
the initial sample, every 1,000th batch and the sampling generator at
each shared checkpoint. At 8,000 updates both had seen 131,072,000 target
positions. A cold startup left the first run at 9,300 of 10,000 planned
steps. We used the latest available common checkpoint at 8,000 throughout.
An additional control turns off the paired objective.

The binary model also saw these same batches through step 8,000. It
starts from [Bit after conversation training](README.md), uses a lower
learning rate and has supervised copy registers. Its 18,000-step run
samples 294,912,000 more target positions. These differences prevent a
direct architectural comparison with the byte models.

| Model | Original pairs ranked | Original pairs generated | New pairs ranked | New pairs generated |
| --- | ---: | ---: | ---: | ---: |
| Bit before lessons | 3 | 13 | 2 | 8 |
| Recurrent without extra loss | 62 | 53 | 42 | 19 |
| Recurrent with extra loss | 85 | 74 | 45 | 36 |
| Transformer with extra loss | 114 | 95 | 87 | 87 |
| Bit, 8,000 steps | 96 | 80 | 54 | 53 |
| Bit, 18,000 steps | 104 | 91 | 91 | 89 |

Each column counts pairs where **both** questions were right, out of 120.
Ranking scores the correct suffix against an equally long alternative
after giving the start of the answer. Free generation starts from an
empty reply, uses greedy decoding and accepts an exact sentence, bare
target or a verified sum. Formatted synonyms can fail this strict check.
No samples were drawn repeatedly to pick a preferred output.

The original probes informed the lessons. The transfer set changes wording,
names, premise order and comparison directions. Prompts can repeat within
a group, especially short sums. A normalized question from the ninth
original pair occurred in each of two public training sources. Removing
that pair gives 73/119 generated for the matched recurrent model, 94/119
for attention and 90/119 for the last Bit model. The new probes had no
normalized matches in the five sources of this training stage. Earlier
training may still contain related text.

The transfer result hides an important weakness. Bit at 18,000 steps
ranked both comparisons correctly on only 1/24 pairs with mixed directions.
The Transformer scored 0/24. Stronger numbers on arithmetic can coexist
with failure to infer a relation from two statements.

| Greedy equation, out of 100 | Familiar | Reworded | Both inputs 10–19 |
| --- | ---: | ---: | ---: |
| Before lessons | 65 | 3 | 0 |
| Recurrent without extra loss | 100 | 78 | 1 |
| Recurrent with extra loss | 100 | 80 | 26 |
| Transformer | 98 | 100 | 62 |
| Bit, 8,000 steps | 100 | 62 | 46 |
| Bit, 18,000 steps | 100 | 57 | 53 |

The dialogue cost also matters. On the larger Smol split, the matched
recurrent model used 1.3142 bits per assistant byte and preferred the
right prompt to a rotated one on 951/1,115 comparisons. Attention used
1.3635 bits and preferred the right prompt on 747. The extra objective
raised recurrent loss from 1.3071. For Bit, response loss rose from
1.0052 to 1.0372 and prompt preferences fell from 1,086 to 1,025.
The 136 short memory probes were still exact. The stress score went
from 138/144 to 136/144. These are single-seed development measurements.

## Long-passage follow-up

We retested the 18,000-step Bit on the [same four-million-byte passage](README.md#four-million-bytes-with-a-stored-name-or-code)
and checked the file, checkpoint and state digests. The scan resumed from
a saved state at 262,144 bytes. It took 556.6 seconds of active CPU time
across the two runs. This excludes the introductions and questions.
The two saved values survived. At the end, appending the question directly
or starting a new question without refreshing either got **0/8** exact.
A half blend with a training-derived state mean got **6/8**. The eight
phrasings query just one name and one code.

The [additional trials](../results/bit/lesson-recall.json) reused the same
twelve introductions, twenty-four reworded questions and twelve unrelated
prompts as the [earlier checkpoint](../results/bit/reuse.json). The same
passage and all twelve cached prefixes passed the existing exact-state
checks. The two checkpoints use separate caches and calibration means.

| Fraction of continuous state retained | Earlier exact / 24 | After lessons / 24 | Earlier unrelated reads / 12 | After lessons / 12 |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 0 | 0 | 0 | 0 |
| 0.5 | 7 | 22 | 3 | 0 |
| 0.125 | 19 | 22 | 3 | 0 |
| 0 | 20 | 22 | 3 | 0 |

At half retention, one reply omitted the final period and another returned
a name when asked for the code. The best previous setting already got
20/24. These are repeated development probes, with more prior training
on the newer model. Twelve negative cases give limited evidence about
unwanted disclosure. Each run reads its own 32,768-byte prefix before
reusing the remaining 3,967,232 bytes when the continuous states agree
bit for bit. The test asks about short items saved before the passage.
It establishes neither retrieval of arbitrary facts from inside a long
document nor a four-million-token context window.

To repeat it, use the 18,000-step checkpoint with the
[passage, recovery and reuse commands](README.md#reproduction-from-the-repository-root).
Supply a new directory for the snapshots because they are specific to
the model. The optional separate verification pass was run on the earlier
checkpoint only.

## How the new training signal works

[Course generation](course.py) builds 240,000 examples, including
87,395 pairs sharing the start of an answer. A second [exercise
source](practice.py) adds 20,000 conversations with distractors to
60,000 copy examples. [Concept lessons](concepts.py) include gravity,
Earth's shape and clarification. The model's improved answer about
Earth's shape is on a taught subject. In a follow-up about a false
premise it sometimes discussed ice instead. The matched Transformer
also failed to correct that premise. For background on the lesson
content see NASA on [planet shapes](https://spaceplace.nasa.gov/planets-round/en/),
[gravity](https://spaceplace.nasa.gov/what-is-gravity/en/) and
[scattering](https://spaceplace.nasa.gov/blue-sky/en/).

[Training](learn.py) puts paired questions in independent rows and
identifies the first byte where their target replies diverge. Given
identical reply prefixes, let `u` and `v` be the two logits for the
first target byte relative to the other byte, one log ratio per prompt.
The added loss is `softplus((v-u)/2)`. A constant preference for a
particular answer cancels. For a bit model the same comparison uses
the first differing bit after the common high bits. This uses ordinary
causal training logits without another forward pass. A weight of 0.08
multiplies this loss. At inference the model receives only the question.

## Reproduce

Use the setup in [the dialogue README](README.md#reproduction-from-the-repository-root).
Run each training command with a new output folder. The final two
commands can be repeated with any of the other checkpoints.

```sh
python -m recurrent.dialogue.data base --base-only
python -m recurrent.dialogue.course school
python -m recurrent.dialogue.practice school
paired_training() {
  python -m recurrent.dialogue.learn --input base --course school --output "$1" --initial "$2" --steps "$3" --paired "$4" --seconds 1200
}
paired_training scan wide/wide-retuned-37.safetensors 10000 .08
paired_training attn wide/wide-attention-37.safetensors 10000 .08
paired_training nopair wide/wide-retuned-37.safetensors 10000 0
paired_training bit broaden/step-2500.safetensors 18000 .08
python -m recurrent.dialogue.evaluate --input base --output paired.json scan=scan/step-8000.safetensors attn=attn/step-8000.safetensors nopair=nopair/step-8000.safetensors bit=bit/step-18000.safetensors
python -m recurrent.dialogue.generalize bit/step-18000.safetensors bit-reasoning.json
python -m recurrent.dialogue.arithmetic bit/step-18000.safetensors bit-equations.json
```
