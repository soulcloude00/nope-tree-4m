# Reopening archived chats with Gemma

This retrieval-augmented generation (RAG) experiment uses a warm Gemma 4 31B text
model and one prebuilt CPU index per conversation. It tests whether a short prompt
can answer questions about a long archive after the model cache has been evicted.
The model sees selected excerpts, 256 recent tokens, the question and chat framing.
The timed turns do not process all four million history tokens through the model.

[`WordHistory.nearby`](../history_index.py) searches case-folded words and adjacent
pairs. It scores nearby matches together, gives extra weight to matching hyphens and
underscores, and follows links twice. Each new search uses a short stretch of text
around the last match, including indented lines for code. Names also get extra
weight when other question terms appear nearby. The search returns up to eight
nonoverlapping excerpts of at most 44 words each, in source order. The method
assumes word boundaries and uses a simple English plural heuristic.

## What the test measures

Each of six four-million-token histories uses a different WikiText-103 window with
synthetic notes inserted. Five questions per history cover ordered codes, a chain
of references, a corrected fact, arithmetic across files and an absent record.
Three histories use alternate phrasing, placements, names and distractors. These
are **development cases**. Their failures guided the search changes. The index
receives only the archive text, and the search receives only the question. The
evaluator checks annotated records after retrieval.

## Finding the records

The [CPU check](../results/gemma4_evidence.json) scores the 24 questions with
evidence. A record counts only if one excerpt contains all of its text. Each
method searches the same six archives. Search time excludes building the index
and formatting the model prompt.

| Method | Excerpts × words | Records found | All records for question | Median search |
| --- | ---: | ---: | ---: | ---: |
| Direct word search | 8 × 56 | 35/66 | 9/24 | 0.43 ms |
| Prior linked word search | 8 × 56 | 42/66 | 10/24 | 1.97 ms |
| Nearby | 8 × 44 | 66/66 | 24/24 | 10.71 ms |
| Nearby | 12 × 44 | 66/66 | 24/24 | 15.25 ms |
| Nearby | 16 × 44 | 66/66 | 24/24 | 20.47 ms |
| Nearby | 24 × 44 | 66/66 | 24/24 | 32.13 ms |

The six absent-record questions have no positive evidence to retrieve. They
are included in the answer test. Retrieving all annotated text leaves open
whether the model follows the links, ignores distractors and computes the answer.

## Answer quality and latency

All six history hashes matched the [earlier word-index experiment](../results/gemma4_word_lookup.json).
The recent-only baseline answered 6/30 exactly, all absent-record questions.
Direct word search scored 15/30 and the earlier linked search scored 16/30.
Those measurements used separate hardware allocations. The [new paired trial](../results/gemma4_nearby.json)
used one H100 80 GB. We alternated which decoder ran first, with 15 starts each.
Each pair selected identical excerpts and produced the same answer text after
trimming whitespace. Both methods scored 6/6 in every question category.

| Decoder with nearby search | Exact | Median first token | Median complete answer | Median for six 20-token answers | Sum over 30 answers |
| --- | ---: | ---: | ---: | ---: | ---: |
| Eager | 30/30 | 150.50 ms | 246.00 ms | 1.268 s | 13.354 s |
| [Streaming session](decoding.py) | 30/30 | 149.62 ms | 205.36 ms | 0.838 s | 10.012 s |

Streaming reduced the sum of completion times by 25.0% and finished sooner
on all 30 pairs. Half the answers were a single token. Median completion time
here should not be used to predict latency for long replies. Each prompt
contained 803–929 tokens with a median of 869. Streaming reached the first
token after a median 149.62 ms including 10.68 ms for search and prompt assembly.
Each turn started without a shared model prefix. The timer ended at generation,
before converting token IDs to text or sending an answer over the network.

One-time work is separate. Reading and tokenizing the source took a median
6.72 s per archive, followed by 3.34 s to decode the archived text and build
the word index. Estimated resident index size was 115.18 MB including the
source text, dictionary and arrays. Graph preparation took 1.45 s after model
load. These timings assume the application keeps the index available between
turns. A missed passage or unrecognized paraphrase can still make the answer
unrecoverable, and this small development result cannot establish general
four-million-token reasoning quality.

## Reproduce

Run from the repository root. Set `MODEL_VOLUME` and `MODEL_PATH` to the existing
Modal volume and local checkpoint path within it. These commands limit execution
time per function invocation. The second starts a billable H100.

```sh
python -m pytest -q test_history_index.py
export MODEL_VOLUME
EVIDENCE_TIMEOUT=240 modal run --detach --write-result /tmp/evidence.json eval_gemma4_modal.py::evidence --model "$MODEL_PATH" --length 4000000 --budgets 8,12,16,24
GEMMA_TIMEOUT=600 GEMMA_CPUS=8 GEMMA_RAM_MIB=49152 modal run --detach --write-result /tmp/nearby.json eval_gemma4_modal.py::run --model "$MODEL_PATH" --experiment nearby --length 4000000
```

## New questions without retuning

The [next trial](../results/gemma4_answer_validation.json) reused the
unchanged 8-excerpt search and streaming decoder on four new 4M archives.
Its [questions](answers.py) use new names, phrasings and distractors.
They match the [65,536-token full-model test](ROUTING.md#do-the-predictions-improve-actual-answers)
in content, with the records at equivalent relative depths in longer
documents. The 4M test measured retrieval followed by short-context
inference. The model did not read all 4M tokens. We alternated order
between recent text alone and recent text plus search. Each answer had
a 40-token limit.

| Prompt | Exact | Records | Complete evidence | Median first token | Median finish |
| --- | ---: | ---: | ---: | ---: | ---: |
| Recent | 4/20 | 0/44 | 0/16 | 66 ms | 617 ms |
| Recent and nearby | 15/20 | 39/44 | 11/16 | 150 ms | 215 ms |

Both methods handled all four absent records. Search also answered 3/4
ordered-code questions, 4/4 chains, 4/4 updates and 0/4 cross-file
calculations. Each incorrect answer lacked a complete required record.
In each calculation the index missed the function definition. The
earlier 30/30 result did not generalize.

The median search prompt was 872.5 tokens. Its median search and assembly
time was 9.42 ms. Tokenizing a history took 5.68 s and building the
115 MB index took 2.82 s at the median. Model loading, graph preparation
and these one-time costs are separate. Reproduce with the `answers`
command in [the routing report](ROUTING.md).

## Following references

The [paired follow-up](../results/gemma4_reference_check.json) tested a change
motivated by the missed functions above. The optional symbol index finds Python
function declarations and assignments in text. It follows a name for up to two
additional steps and selects at most the last two declarations per name.
It never executes the text. Search also prioritizes distinct capitalized query
terms before returning multiple matches for the same name. Both methods use
up to eight 44-word excerpts, the same recent text and a 40-token output cap.

The first four archive digests match the previous experiment. The baseline
reproduced every answer hash, prompt length and evidence indicator on these
20 questions. A second panel used four new 4M backgrounds with new names,
phrasing, record formats, distractors and arithmetic. Both panels use synthetic
records in WikiText-103. Each history contributes five questions.

| Panel | Search | Exact | Required records | Complete evidence |
| --- | --- | ---: | ---: | ---: |
| Original | Nearby | 15/20 | 39/44 | 11/16 |
| Original | References | 19/20 | 43/44 | 15/16 |
| Fresh | Nearby | 10/20 | 27/44 | 7/16 |
| Fresh | References | 15/20 | 41/44 | 13/16 |

Across both panels, reference search gained ten answers and lost one (34/40
vs 25/40). The biggest difference was calculation across files, 7/8 vs 0/8.
Both methods answered all eight absence questions. Four errors lacked a complete
record. One chain and one calculation failed even with all records present.
These are small, related trials. They establish neither open-domain accuracy
nor native four-million-token model recall.

| Median over 40 turns | Prompt tokens | Search and assembly | First token | Finish |
| --- | ---: | ---: | ---: | ---: |
| Nearby | 858 | 12.2 ms | 149 ms | 219 ms |
| References | 861.5 | 11.7 ms | 150 ms | 222 ms |

Timings include search. The trial alternated order, cleared the prefix between
turns and reused prepared CUDA graphs. Across eight histories the median
tokenization time was 6.90 s, the word index took 3.46 s and scanning for
declarations took another 91 ms. Both indexes used about 115 MB by the array
and object size estimate. These one-time costs, graph capture and model loading
are separate. All four million tokens were available to search. The largest
prompt sent to the model contained 932 tokens.

The following billable H100 run includes the [65K paired readout](ROUTING.md#reusing-the-sparse-prefix-and-reading-all-keys-at-answer-time).
Set the volume and checkpoint variables as described above.

```sh
python -m pytest -q test_history_index.py gemma4/test_answers.py
export MODEL_VOLUME
GEMMA_TIMEOUT=540 GEMMA_CPUS=4 GEMMA_RAM_MIB=49152 modal run --detach --write-result /tmp/references.json eval_gemma4_modal.py::run --model "$MODEL_PATH" --experiment references
```
