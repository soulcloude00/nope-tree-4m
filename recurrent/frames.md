# Learning from earlier questions in one session

Can earlier *questions*, without any answers, help interpret a new field
name? The [trained station reader](README.md#transferring-unfamiliar-field-names)
starts at 296/648 correct codes for three alternate names. The
[online reader](frames.py) reaches **612/648 (94.4%)**. It identifies
the intended word and field as well as returning the correct code on
**588/648 (90.7%)**. A spelling-only version ties these two scores.
The advantage of a trained word representation depends on the words.

## What the reader can see

The 303,936-parameter supervised reader processes completed records and
stores the most recent value it identified for each station and field.
Its weights, writes and key selection are fixed for all methods.
We retain the same three trained readers and the exact question order
from the [single-question experiment](results/transfer.json). Terms
used for evaluation can occur in language model pretraining.

1. Normalize case and mask each number. Skip questions that contain
   a learned field name or have anything other than one numeric span.
   For each unfamiliar word, remember which other words appeared in
   that position with **identical left and right context**. The current
   question is included. History resets at the start of each record list.
2. Link words that occurred in the same position. Accept a single
   candidate word whose connected component has exactly three members
   and is witnessed by at least two distinct contexts. A fourth member
   breaks the match. The tracker retains 256 contexts by recency and
   up to four alternatives per context. The separate word vector cache
   and the records themselves are additional storage.
3. Try all six assignments to the three learned fields. Maximize the
   sum of cosine similarities. Compare two representations, one from
   the frozen byte language model and one from one-hot byte vectors.
   Both use the first letter and a normalized sum over the word with
   a leading space. Require a unique winning permutation, agreement
   on the entire permutation and at least one independent nearest-field
   vote for the current word.
4. Veto a proposed change unless the stored code also matches the
   most recent two-number line containing that station and a single
   known field. Either number can be the key for this check. It can
   reject the reader's value but cannot supply a new one. On every
   abstention, fall back to the original reader.

## What changed

Percentages pool three reader seeds. **Strict** requires the new mechanism
to select the intended word and field and return the correct code. Even a
correct fallback scores zero under this definition. The two single-view
controls keep the same linking, nearest-field and latest-record checks.

| Questions in original order | Per seed | Original | Spelling only | Byte model only | Both | Strict, both | Both, shuffled |
|---|---:|---:|---:|---:|---:|---:|---:|
| Familiar terms | 216 | 98.0 | 98.0 | 98.0 | 98.0 | 0.0 | 98.0 |
| Three alternate terms | 216 | 45.7 | 94.4 | 77.9 | 94.4 | 90.7 | 94.0 |
| Four new templates | 864 | 51.9 | 82.9 | 74.5 | 82.9 | 71.6 | 96.0 |
| Nine different initials | 2,592 | 35.1 | 41.4 | 25.4 | 35.1 | 0.0 | 35.1 |
| Three additional triples | 864 | 38.0 | 62.1 | 71.4 | 74.8 | 62.6 | 75.0 |
| Two names for the same field | 864 | 48.6 | 80.9 | 80.9 | 80.9 | 61.3 | 80.9 |
| Varied openings and new terms | 864 | 42.3 | 73.7 | 57.1 | 51.8 | 30.6 | 51.7 |

The last column averages three deterministic within-list shuffles.
All four orders preserved every originally correct answer under the
two-view rule across the seven panels. Familiar outputs were byte-for-byte
identical, including 13 original errors in 648 questions. These are
paired observations on synthetic data, with many repeated forms.
There is no general no-regression guarantee. In particular the byte
model alone lost 753 originally correct answers on the different-initial
panel in original order.

The last panel was frozen after inspecting the others. It mixes eight
lead-ins with four templates. Spelling alone does better here even on the
strict measure (60.2% versus 30.6%). Different initials defeat the
two-view rule almost completely. Seeing all three terms in two common
contexts is a strong structural assumption, and two terms can refer to
the same field. The duplicate panel deliberately violates the assumed
bijection. These numbers measure one narrow memory task, separate from
free-form language modeling or four-million-byte generation.

## Reproduction

Train the [local byte model and baseline reader](README.md#transferring-unfamiliar-field-names).
The experiment needs only the local byte model. It fits the same
three small readers. Export requires the saved original-term reader.

```sh
python -m recurrent.frame_eval --write recurrent/local/frames.json
python -m recurrent.summarize recurrent/local/frames.json
python -m recurrent.export --reader recurrent/local/base37.safetensors \
  --vocabulary known --output recurrent/local/try-questions.html
```

Open the generated page at `#alignment`, clear the earlier questions
and try again. The examples remain editable. The [full report](results/frames.json)
includes per-seed answer hashes, gains, losses, the permutation controls
and each question order. [Tests](test_frames.py) reproduce the panel and
order digests and compare every original-reader output hash to the
earlier experiment on the four shared panels.
