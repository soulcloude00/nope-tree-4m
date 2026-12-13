# What can the byte model retrieve from four million bytes?

A correct answer can come from generation, substring lookup or extraction.
Each needs its own control. We count an answer only when every requested
byte agrees with the most recent assignment. A separate word retrieval
test also requires the correct source offset. The record histories are
synthetic. A separate quotation test uses real text. Both use
**4,000,000 bytes** per history. Qwen and Gemma use a
different unit and different models.

## Following one verified source

The [multiple-match predictor](scaling.md#weighing-all-matches-by-how-much-the-predictor-expected)
inspects up to 24 recent locations from a four-byte hash bucket. Each
candidate is checked for actual equality, up to 64 bytes. This works
well for continuous text. In a log full of numbers the fourth character
of a code can be difficult. Its immediate context may be just a space
and three common digits. The original source can fall out of the search.

The [cursor](continuation.cpp) retains one extra position and its
verified match length. At a given step let $t$ be the number of bytes
already consumed and $p<t$ a source whose next byte is $x_p$, using
zero-based positions. Our invariant for a live cursor of length $L$ is

$$x_{t-L:t}=x_{p-L:p},\qquad L+(t-p)\le N,$$

where $N$ is the ring size. Commit the pending forecast when $x_t$
arrives. If $x_t=x_p$, increment both positions and the length, capping
the latter at $N-(t-p)$. Equality extends by exactly one byte and the
source distance stays constant. If the byte differs, clear the cursor.
Compare this candidate with the new verified matches, preferring longer
matches and then more recent positions. A hash collision alone never
creates a match. The cursor may survive removal from the probe list.

Use the chosen successor as a point mass. Learn a mixture of the point
mass and the input network with the same [ten masses and updating
rule](scaling.md#weighing-all-matches-by-how-much-the-predictor-expected)
as the earlier predictor. A point mass needs only 24 bins, from eight
length bands and three probability bands. This gives an excess log loss
bound of 24 bits per unbroken prediction stream relative to the input
in exact arithmetic. The bound gives no guarantee on greedy generation.

The cursor idea has precedent in the match models of
[PAQ and ZPAQ](https://www.mattmahoney.net/dc/dce.html). The experiments
below isolate the continuity of a verified location and the role of an
explicit prompt boundary in a calibrated neural readout.

## Why a question boundary matters

A log can end with text that also occurs immediately before an obsolete
entry. Counting that extra evidence can give the **older** entry the
longer match. To start a question at position $b$, discard the pending
cursor and cap new matches by $t-b$. The index, network state and trained
calibration bins stay live. If two records match the entire question,
the later position wins. There is no search for a special delimiter,
identifier format or particular field word.

The [original histories](results/stream.json) have 24 codes each and
eight revisions. [Replaying them](results/prefix_trials.json) with the
same seed-37, 360,960-parameter model gave the following exact counts.
Each answer is four greedy bytes. The frozen base and fixed mixture
reproduce the original outputs for every question.

| Method | Unchanged, literal | Revised, literal | All literal | Reordered words |
| --- | ---: | ---: | ---: | ---: |
| Original network and phrase index | 0/48 | 0/24 | 0/72 | 0/72 |
| Fixed output interpolation | 29/48 | 17/24 | 46/72 | 0/72 |
| Multiple matches | 12/48 | 21/24 | 33/72 | 0/72 |
| Advance the longest match | 48/48 | 9/24 | 57/72 | 0/72 |
| Advance from the question boundary | 48/48 | 24/24 | **72/72** | **0/72** |
| Also extend and calibrate per question | 48/48 | 24/24 | **72/72** | **0/72** |
| Direct last-16-byte lookup | 48/48 | 24/24 | 72/72 | 0/72 |

In 36 of 39 failed multiple-match answers the first wrong character
was the fourth byte. In every stale cursor answer, the older record
matched at least 64 bytes of context including preceding filler. The
newer matched only the 41 bytes of the question. Both observations
informed development. This is a diagnostic result on reused inputs.
The direct lookup equals the best generated score on literal questions.

## Time and memory for follow-ups

The [stream API](stream.py) supports an independent full copy and an
exclusive reversible trial. The latter saves the small recurrent and
prediction state and records each modified ring byte, link and bucket.
On exit it undoes changes in reverse order, including after exceptions.
It rejects nested trials and writes beyond the reserved length. For
concurrent branches, make independent copies. One trial at a time may
mutate a given prefix.

The measured prefix used 68,046,336 bytes in the two native indexes.
For a trial of at most 51 bytes, the native journal and saved prediction
state reserved 19,552 bytes. Both numbers exclude Python objects, the
model, tensor buffers and allocator overhead. After one warmup per path
we alternated order and matched the four generated bytes on **144/144**
calls to the multiple-match predictor. The timing comparison uses the
same predictor on both paths.

| Method | Median first byte | Median four bytes | 95th percentile, four bytes |
| --- | ---: | ---: | ---: |
| Copy prefix | 29.36 ms | 39.65 ms | 141.84 ms |
| Restore in place | 8.12 ms | 18.29 ms | 67.07 ms |

These are one-thread local measurements under variable system load.
The median one-time history preparation was **363.37 seconds**. The
short call durations require that the history already be in memory.
There is no network transit, speech processing or multi-user scheduling
in these numbers. The timing distribution is specific to this run.
This prefix processes a distribution for every byte to update the
calibrator. Earlier timings with one projection per chunk measure a
different computation.

## When the source is right but its probability is too small

The next [stress test](stream_eval.py) uses three new histories, seven
uppercase letters for each identifier, 8-character hexadecimal values
and 9, 42 or 120 common bytes after the identifier. Each history has
24 devices and eight revisions sharing from zero to at least seven
leading characters with the old values. The repeated filler also contains
random hexadecimal strings. We froze two changes before this comparison.

* Starting a query excludes leading filler as above.
* The 64-byte cap still limits each fresh candidate search. We also
  allow the live cursor to extend beyond 64 bytes through checked
  one-byte advances. As soon as a match grows longer than 64, no new
  capped match can displace it while its bytes agree and fit in memory.

Both cursor rules scored **0/72**. A perfect proposal can be suppressed
when many very similar contexts elsewhere in the log have random
continuations. A diagnostic on a smaller 160,000-byte replica of the
first seed supplied the true preceding answer bytes. The extended cursor
then proposed the right location on 192/192 steps, but the calibrated
network gave it the highest probability on only 99. We used this failure
to design the following rule and retested on the same inputs.

### Calibrating a single question

Let $r_t=(1-m_t)p_t+m_t\delta_{c_t}$ be the streaming cursor prediction.
For a new question, start a fresh Bayesian mixture with the same ten
copy strengths $a$ and prior $1/2$ on zero, $1/18$ on each other choice.
Use it **only** when the entire question so far is verified and the
source and its successor both precede the start of the question.
This condition is decided before the next byte. Else use $r_t$ alone.

$$P_t^{(a)}=(1-a)r_t+a\delta_{c_t}, \qquad
P_t=(1-\bar a_t)r_t+\bar a_t\delta_{c_t}.$$

The final copy mass is $m_t+(1-m_t)\bar a_t$. After observing $y_t$,
multiply each local weight by $1-a+a\mathbf{1}_{y_t=c_t}/r_t(y_t)$
and renormalize. The global cursor updates exactly as it would have
without this additional mixture. Its observed log likelihood is already
available when updating the local mixture. The marker resets one small
bank. There is no new search or learned neural weight.

By the [prior-weight bound](scaling.md#a-cumulative-loss-guarantee), the
total excess loss on observed bytes is at most **one bit per marked
question** over the extended streaming cursor. That includes the supplied
question. It gives no one-bit guarantee on the answer alone, for which
the posterior has already changed, or on greedy accuracy. The
[explicit test](test_continuation.py) compares probabilities with full
distribution updates including an unexpected continuation.

The [recorded stress comparison](results/boilerplate.json) uses the same
three inputs for every method. The eight-byte answers are decoded
greedily, without a hexadecimal vocabulary constraint. We verified every
older output against the first pass, including updated and unchanged codes.

| Method | 9 repeated bytes | 42 repeated bytes | 120 repeated bytes | All | Revised |
| --- | ---: | ---: | ---: | ---: | ---: |
| Longest cursor with question boundary | 0 | 0 | 0 | 0/72 | 0/24 |
| Extend a verified cursor | 0 | 0 | 0 | 0/72 | 0/24 |
| Extend and calibrate each question | 24 | 24 | 24 | **72/72** | **24/24** |
| Copy after last 16 bytes | 24 | 3 | 3 | 30/72 | 15/24 |
| Copy after the full query | 24 | 24 | 24 | 72/72 | 24/24 |

The literal control searches the full text for the last complete
occurrence. With a complete cue and an answer length supplied by the
caller, that solves this task exactly. The result shows when a streaming
distribution can reproduce that behavior with bounded local probes.
A lookup can be simpler for a pure exact-match application.

A matching cue can still lead to a wrong or obsolete guess. The probe cap
can exclude the desired record, and a more recent source might diverge
after many identical bytes. A recorded value can occur in a quotation,
and a new line can describe a different event rather than a revision.
The generator always emits the requested number of bytes, including
when the key is missing. It offers no general abstention guarantee.

## Reading reworded questions as word lookup

Why can an explicitly queried index do well when free generation fails?
On the original paraphrase questions the station identifier and field
name survive. A [lexical control](terms.py) can retrieve the corresponding
line and select a word that is missing from the question. It uses no
task labels, numeric regular expression, list of station fields or neural
checkpoint. It operates on a completed document and returns a word plus
the line's byte offset, or abstains. The question is given separately.

**Original logs.** Even simple term overlap finds all 72 values on the
changed wording. It also produces **72 false answers** on 72 queries
about absent identifiers. Testing only the requested codes would have
missed this problem.

### Distinguishing keys, values and unrelated words

Split each line into ASCII alphanumeric words and compare in lower case.
For a word $w$ retain the number of lines $n_w$ containing it and at most
the 32 most recent offsets of such lines. Retrieve the union of the query
words' offsets. For a query of $m$ distinct words there are at most
$32m$ candidates. Memory for the dictionary still grows with vocabulary
and postings, and the original text must be available.

1. **Plain.** For $N$ nonempty tokenized lines, maximize the sum of
   $\log((N+1)/(n_w+1))$ over matched words and break ties by recency.
   Return the rarest word on the winning line that is missing from the
   question. Abstain on a rarity tie, zero evidence or an empty difference.
   This uses [inverse document frequency](https://nlp.stanford.edu/IR-book/html/htmledition/tf-idf-weighting-1.html).
2. **Guard.** Also abstain if at least two missing words are rarer than
   every matching word. The query may lack a subject.
3. **Slots.** Treat terms occurring in at most $\lfloor\sqrt{N}\rfloor$
   lines as holes. Consider up to 32 words per line, skipping longer lines
   during pattern discovery. Use the union of retained offsets of frequent
   words. Two different frequent words appearing with identical left and
   right contexts after masking reveal alternatives. When an alternative
   occurs in a query, require all such words and all its known rare terms
   on one line. Choose the most recent complete match. Otherwise use the
   guarded overlap rule.
4. **Alignment.** Multiple rare words may remain on a line. With a slot
   match and at least one rare anchor, compare possible alignments of
   previously observed patterns. This adds evidence for which words
   belong to the underlying record.
5. **Shared edits.** Give priority to removal of a contiguous extra
   phrase when independent patterns support the same edit. Use the
   alignment comparison among tied candidates. Abstain on a remaining tie.

For alignment, let $s$ be the masked source line of length $n$ and $A$
the source positions of required query terms. For each observed template
$u$ of length $k>|A|$ containing a required field term, count all increasing
placements into $s$ matching every symbol and covering $A$. Holes must
match holes. Write $F(i,j)$ for the count placing the first $j$ template
symbols in the first $i$ source positions. In zero-based notation,

$$F(i+1,j)=\mathbf{1}_{i\notin A} F(i,j)+
\mathbf{1}_{j>0,\ s_i=u_{j-1}} F(i,j-1).$$

Start at $F(0,0)=1$ with other entries zero. Compute a corresponding
backward table $B$ with $B(i,j)$ counting placements of $u_{j:}$ in
$s_{i:}$. For position $i$ the number of alignments that include it is

$$C_i(s,u)=\sum_{j:s_i=u_j} F(i,j) B(i+1,j+1).$$

This is $O(nk)$ work for all positions for one template. Weight each
$C_i$ by the observed template count divided by $\binom{n}{k}$ and sum
over templates and candidate occurrences. The denominator corresponds
to uniformly placing $k$ positions. Multiplying through by $n!$ allows
integer comparisons. The [test](test_terms.py) verifies 400 random small
instances against enumeration including repeated words and forced anchors.

For shared edits, delete one contiguous block containing a hole and
no required position. The remainder must be an observed template. For
each candidate occurrence outside the block add the count of that shorter
template times the number of **other distinct pattern types** that admit
deletion of the same block. A single pattern cannot vote for its own
edit. This is a heuristic for learning which insertions are incidental.
It can make confident errors, particularly at the end of a record.

### Transfer to separate synthetic histories

The [generator](term_eval.py) creates three four-million-byte histories
per condition. For each of the new histories we ask 96 questions about
unchanged values, 96 about revisions, 192 about missing subjects and
192 about unassigned fields. Values and subjects are distinct lowercase
strings of five to eleven characters from the same generator. A revised
value may use a different sentence pattern. The reader sees the whole
history. Labels and the source offset are used only for scoring.

On the dense records each subject has three of six fields. Plain overlap
solved all 288 unchanged queries but only 206/288 revisions. It abstained
on 16/576 absent subjects and 0/576 missing fields. The guard recovered
all 576 absent subjects and still failed the missing fields. Discovering
alternatives resolved all four conditions in this template family.

A harder test inserts another rare name. The table isolates the records
with that extra name. A correct answer requires both value and source.

| Extra text on the queried line | Slots only | Alignment | Shared edits | Incorrect, shared | Abstained, shared |
| --- | ---: | ---: | ---: | ---: | ---: |
| Signature at the end | 0/138 | 69/138 | 116/138 | 22 | 0 |
| Verification at a random word boundary | 0/275 | 193/275 | 266/275 | 0 | 9 |
| Four new insertion forms, new fields and wording | 0/355 | 258/355 | **350/355** | 0 | 5 |

On the final panel the shared edit rule also solved all 221 remaining
positive questions and abstained on all 1,152 negatives, giving **571/576**
positive answers. These negatives are clean missing keys. The final
generator was set up before running that comparison. The other panels
informed development. [Full counts and hashes](results/terms.json)
include abstentions and all controls. Repeating templates over many
random IDs does not give thousands of independent language tasks.

These tests assume repeated line structures, shared identifiers and
literal field terms. A renamed field, a frequent value, a multiword
answer, more than 32 newer occurrences or an identifier used in another
role can break the method. It does not explain the neural model's output
and cannot be counted as success on the [unfamiliar field-name
experiment](README.md#transferring-unfamiliar-field-names).

## When can a greedy answer skip the remaining neural calls?

Suppose a verified source covers all bytes since a marked prompt began.
It predicts one next byte $c$. With copy mass $m$ and underlying
distribution $p$, its probability is $m+(1-m)p(c)$. If $m>1/2$, $c$
must win against every alternative, regardless of the model logits.

For a bank with posterior random copy weight $A$ (including the atom
at zero), a hit multiplies the weight of each $a$ by $1+ka$, where
$k=1/p(c)-1\ge0$. Consequently

$$
E_{\mathrm{hit}}[A]-E[A] =
\frac{k\,\mathrm{Var}(A)}{1+kE[A]}\ge0 .
$$

The prompt bank uses the streaming predictor as its baseline. Both
that bank and any global bank updated along a run of hits obey the same
monotonicity argument. Let $\ell$ denote the prompt mean and $g$ the
global mean for the current length and neural confidence. The total
copy mass is $\ell+(1-\ell)g$. We check a conservative floor of 0.51
using either $\ell$ alone or every possible global confidence bin at
every length still needed. This avoids predicting future neural scores.

The [implementation](continuation.cpp) also verifies geometric conditions.

* The source and the requested bytes must precede the prompt. The
  advancing match must cover the full prompt through the last decision
  without exceeding the history horizon or extension cap.
* Below 64 matching bytes it must be possible to find the current
  source within the 24 probes. This proves all more recent tied sources
  have been considered. Any future, newer full match would imply a newer
  full match now by deleting the same number of final bytes. Once the
  span reaches 64 the advancing source becomes longer than any fresh
  probe at the next step.
* Check the first greedy byte against the computed scores. If any check
  fails, continue ordinary decoding. The monotonicity proof assumes
  exact arithmetic and finite logits. The margin helps with rounding.

The shortcut returns a **terminal greedy suffix**. It has no sampling
guarantee and does not advance the model through skipped bytes. To
continue from that answer, feed them back or run ordinary decoding.

### Held-out prose

The [72 paired trials](results/quotes.json) use one four-million-byte
history made from WikiText-2 validation and test, Calgary book1, book2
and part of news. Eight stratified random positions per cue length
(16, 64, 256 bytes) and answer length were fixed without inspecting the
text. We compare the ordinary and shortcut outputs at each position
in alternating order, with a shared resident prefix, including prompt
processing and rollback. A literal control takes the bytes after the
last exact occurrence of the cue. Success means matching the original
continuation at the sampled position, even if the cue occurs elsewhere.

| Answer bytes | Correct, either decoder | Literal | Skipped neural calls | Median paired wall speedup |
|---|---:|---:|---:|---:|
| 8 | 19/24 | 23/24 | 116/168 | 1.16× |
| 64 | 22/24 | 24/24 | 1,332/1,512 | 4.47× |
| 256 | 19/24 | 24/24 | 4,799/6,120 | 6.80× |
| All | 60/72 | 71/72 | 6,247/7,800 | 3.23× |

Every paired output was identical. At least one call was skipped in
58 trials. Wall time improved in 62 trials, with a ratio of total times
of 3.20×. Median paired thread CPU speedup was 2.93×. Eight-byte
requests sometimes slowed down. The initial history took 174.32 seconds
on a shared CPU using the native FP32 360,960-parameter model. These
paired times exclude that work. This measures quotation with an exact
source, where even literal search gets more original continuations
right. It gives no speed guarantee on new prose.

Use the [Calgary inputs](scaling.md) and the native library for this test.

```sh
VECLIB_MAXIMUM_THREADS=1 OMP_NUM_THREADS=1 python -m recurrent.quotes \
  --library recurrent/local/native.so --write recurrent/local/quotes.json
```

For a stored history, [saving the minimum state for a new question](opening.md)
allows the native model to rebuild its indexes from the original bytes.
A separate approximate mode can open an existing file without a prior save.

## Reproduction

Use the CPU checkpoint and compiled library in the [setup](scaling.md#reproduction).
The final command needs no checkpoint. It tests the lexical control.

```sh
python -m recurrent.stream_eval --library recurrent/local/memory.so --trials --write recurrent/local/prefix_trials.json
python -m recurrent.stream_eval --library recurrent/local/memory.so --stress --write recurrent/local/boilerplate.json
python -m recurrent.term_eval --write recurrent/local/terms.json
```

To try a question after a byte history, use a local file and supply the
literal cue separately. No delimiter is inserted. The model processes the
history in chunks of 2,048 bytes. This command uses greedy decoding.
Add `--certify` to enable the terminal shortcut described above.

```sh
python -m recurrent.generate --continuation cursor --library recurrent/local/memory.so \
  --history path/to/history.txt --prompt 'The registry code for station 174203 is ' \
  --temperature 0 --bytes 4
```

For repeated questions keep a [Stream](stream.py) alive and feed the
prefix once. The trial limit counts input bytes and generated bytes that
are fed back. It can exceed the number of bytes actually consumed.

```python
from pathlib import Path
from recurrent.generate import load
from recurrent.stream import Stream

model = load(Path("recurrent/local/wiki37.safetensors"))
stream = Stream(model, library="recurrent/local/memory.so", continuation="cursor")
with open("path/to/history.txt","rb") as file:
    while block := file.read(2048):
        stream.feed(block)

def ask(question, count=4):
    with stream.trial(len(question) + count):
        stream.continuation.start_prompt()
        output = bytearray()
        for _ in range(count):
            scores = stream.feed(question if not output else bytes(output[-1:]))
            output.append(int(scores.argmax()))
        return bytes(output)
```
