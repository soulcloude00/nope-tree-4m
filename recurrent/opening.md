# How quickly can a saved history be reopened?

On a single CPU thread, an 11M recurrent model reopened a four-million-byte
history in **104 ms** using the original bytes and a **10,352-byte** state file.
This measurement assumes that weights are loaded, the local files are in
the operating system's cache and the history has been processed once.
The first full pass took **410 s**. Answer generation is a separate cost.
The result applies to a frozen recurrent byte model with its cursor reader.
Gemma, Qwen and prompt tokens use different models and units.

## Which state is sufficient?

A [saved prefix](prefix.py) accepts independent questions. Starting a new
question sets the origin to the end of the history, clears the active match
and initializes a fresh local copy prior. That boundary matters.

* The [neural evaluator](inference.py) only needs its final recurrent
  state and future input bytes and phrase reads. The small baseline keeps
  1,152 bytes of FP32 state. The four-layer 11M model keeps 8,192 bytes.
* The [index of past successors](reader.cpp) depends exclusively on the
  original text. At each width, a position stores the bucket of the
  preceding bytes and the link to its predecessor. Entries older than
  the retention window are unreachable. Rebuild only the live entries
  and the final pending bucket. The cursor has a separate four-byte
  index with the same property.
* The [cursor predictor](continuation.cpp) also needs its 24 global
  calibration banks. Each has nine relative log weights and one mean,
  all FP64. These take 1,920 bytes in total. The other copy rules and
  their probability histories have no path to a cursor prediction.
  Resetting the leader removes the pending cursor forecast, so the last
  logit row before the boundary is unnecessary.

After the boundary, identical model state and rebuilt indexes give
identical first scores. A consumed byte advances identical states and
updates the same bank with the same observation. Induction gives identical
scores throughout the question for a fixed numerical implementation.
Rollback restores the prefix for another independent question.

The files add 240 bytes of integrity data and format overhead in this
build. The reconstructed indexes still occupy about 68 MB, excluding
weights, scratch buffers and allocator overhead. Rebuilding takes linear
time in the size of the history. This saves neural replay. It does not
compress the original history into 10 KB or support arbitrary continuations
of an interrupted multi-source stream.

## Measurements

The [quotation experiment](recall.md#held-out-prose) fixes the held-out
history and 72 cues. The initial implementation replayed all the index
insertions. In [small](results/reopen.json) and [11M](results/reopen11m.json)
runs we also compared the hashes of all 256 raw scores across **15,864**
prompt and autoregressive positions per model, including all ring-buffer
wraps. Every hash matched. Median times across six reopens were 488 and 614 ms,
respectively, before skipping obsolete insertions.

The optimized implementation below times one full pass and five
randomly interleaved trials for each other method per model. We time
reading the history and optional state file, checking identities,
allocating the indexes and preparing the model. We exclude weights
loading, writing the save, scoring and answering. These are elapsed times
on a shared Apple Silicon CPU with FP32 weights. They vary with system load.
[Small model details](results/opening.json) and [11M details](results/opening11m.json)
include calling-thread times. These are separate runs from the earlier
quotation and index benchmarks.

| History preparation | 361K time | 11M time | 361K exact quotes | 11M exact quotes | Changed outputs vs full, 361K / 11M |
|---|---:|---:|---:|---:|---:|
| Full neural pass | 50.79 s | 409.86 s | 60/72 | 60/72 | 0 / 0 |
| Exact save | 77 ms | 104 ms | 60/72 | 60/72 | 0 / 0 |
| Full index, no neural history | 74 ms | 110 ms | 58/72 | 56/72 | 10 / 13 |
| Full index, last 2,048 neural bytes | 98 ms | 299 ms | 60/72 | 60/72 | 8 / 7 |
| Full index, last 16,384 neural bytes | 288 ms | 1.70 s | 60/72 | 60/72 | 7 / 10 |
| Full index, last 65,536 neural bytes | 856 ms | 6.37 s | 60/72 | 60/72 | 7 / 10 |
| Retain only the last 2,048 bytes | 21 ms | 215 ms | 0/72 | 1/72 | 72 / 70 |

A partial pass initializes the neural and calibration state at the
chosen cutoff. All earlier bytes remain available through the index.
It is an approximation even where the number of correct quotes stays
the same. Literal search alone recovered 71/72 original continuations.

### Text beyond the history

We start a new marked stream at byte 188,469 of Calgary news, immediately
after the last history byte. Feed 65,536 bytes and predict the following
byte at every position. The original prediction never changes the next
input. The held-out continuation is one correlated stretch of text.

| Model and history | Bits per byte | Correct | Gained | Lost | Changed top predictions |
|---|---:|---:|---:|---:|---:|
| 361K full or saved | 3.38958 | 36,282 | 0 | 0 | 0 |
| 361K full index, last 2,048 neural bytes | 3.35117 | 38,155 | 2,746 | 873 | 5,963 |
| 11M full or saved | 3.28585 | 36,986 | 0 | 0 | 0 |
| 11M full index, last 2,048 neural bytes | 3.24494 | 38,549 | 2,488 | 925 | 6,209 |

In the optimized tests all 72 greedy outputs agreed after exact reopening
and all fresh-text log probabilities passed bitwise comparison. The partial
pass improved aggregate loss on this stream but changed many decisions.
Even the first 256 positions can behave differently. Both the neural state
and learned copy probabilities change under a partial pass. The test
cannot isolate which one matters more.

## Try it locally

Build the [native library](scaling.md#optional-cpu-evaluator) and prepare a
[CPU checkpoint](README.md#try-a-local-continuation). Supply an unchanged
history of 1 to 4,000,000 bytes. The CLI generates a fixed number of greedy
bytes after a literal cue.

```sh
python -m recurrent.prefix --library recurrent/local/native.so --history path/to/history.txt \
  --prompt 'The registry code for station 174203 is ' --bytes 4 --save recurrent/local/chat.safetensors
python -m recurrent.prefix --library recurrent/local/native.so --history path/to/history.txt \
  --prompt 'The registry code for station 183002 is ' --bytes 4 --saved recurrent/local/chat.safetensors
```

Use `--neural-tail 2048` by itself for approximate first opening. Leave
out all three switches for a full pass. A partial pass cannot produce
an exact save. The API accepts repeated calls to `prefix.ask(cue, count)`
on one in-memory `CursorPrefix`.

Use only trusted local state files. Treat derived states as private.
The CLI creates a new file with owner-only permissions and refuses to
overwrite it. Integrity checks cover the text, model weights, native
binary, settings and tensors. A digest catches accidental changes and
does not authenticate an untrusted sender. Keep the same CPU environment,
software and numerical settings. The original text remains necessary.

To repeat the tests, also prepare the [Calgary files](scaling.md#reproduction).
The first command checks complete score traces. The second compares
first opening to restoration and scores the next text. Add
`--checkpoint recurrent/local/wiki11m.safetensors` and use different
output paths to repeat at 11M.

```sh
OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 python -m recurrent.reopen \
  --library recurrent/local/native.so --write recurrent/local/reopen.json
OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 python -m recurrent.opening \
  --library recurrent/local/native.so --write recurrent/local/opening.json
```
