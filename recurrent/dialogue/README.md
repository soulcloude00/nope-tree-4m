# Bit, a small recurrent conversation experiment

Bit predicts the next bit of a UTF-8 stream. A four-layer recurrent network
updates every eight bits. There is no self-attention, KV cache or learned
subword vocabulary. The eight-bit framing, role markers and the byte model
used to initialize the weights are still part of the method. The model
generates text. A browser can optionally speak that text using a device voice.

This line of work is separate from the sparse Qwen and Gemma experiments.
Sequences here count **bytes**. The [GPU comparison](../gpu/README.md) uses
a related byte model with a phrase reader. Bit disables that reader.

The [paired follow-up](PAIRED.md) measures free answers and answer rankings
after the same lessons on recurrent and Transformer controls. This page
describes the earlier checkpoints before those lessons. The
[claim-correction tests](REVIEW.md) cover false premises, delayed
questions and the trade-off between explanation accuracy and chat quality.
The [475M experiment](../pretrain/README.md) continues the lesson checkpoint
on unlabeled documents and measures plain-text prediction.

## What worked and what failed

The `broaden` checkpoint has 11,029,768 parameters. It often answers a
greeting and can learn to store a short name or code. It can also return
fluent text on an unrelated subject. Answer likelihood and topic keywords
do not establish correctness. Results below describe one training path.

| Greedy full-sentence memory checks | Core, out of 136 | Reworded subset, out of 24 | Stress, out of 144 |
| --- | ---: | ---: | ---: |
| Turn model, before register training | 24 | 0 | — |
| Same extra training without registers | 91 | 21 | 17 |
| With registers | 136 | 24 | 88 |
| With registers muted at inference | 15 | 3 | — |
| More public dialogues | 136 | 24 | 100 |
| Added relevance objective | 136 | 24 | 106 |
| Broader copy exercises | 136 | 24 | 138 |
| Final weights, registers muted | 42 | 12 | — |

[Generation evidence](../results/bit/generation.json) covers the [core prompts](challenge.py)
and [stress prompts](stress.py). Core memory scores require the full final
sentence, including punctuation. The first model with registers and the
plain control saw the same first batch and sampling schedule. Disabling
registers also disables their availability and completion signals.
The stress test includes UTF-8 names, two-part names, distractors, updates
and 8–32-byte copy requests. We saw the failures before broadening the
lessons, so this is a development set. On other short probes the final
model matched a fact keyword in 4/8 replies and a topic keyword in 9/12.

[Reasoning evidence](../results/bit/reasoning.json) tests whether a change in
the prompt changes which of two fixed answers has higher likelihood. The
two answers are equally long and the correct choice reverses within a
pair. Ties count as misses. The five groups are attributes, comparisons,
location following, addition and two-step arithmetic. Some questions
repeat. The scores are descriptive and do not assume independent trials.

| Initial checkpoint | Correct choices / 240 | Both prompts right / 120 |
| --- | ---: | ---: |
| Bit after dialogue training | 123 | 3 |
| Two-anchor byte model after WikiText | 119 | 0 |
| Transformer after WikiText | 120 | 0 |

The two WikiText controls use a phrase reader and ordinary prose prompts.
Bit has much more training and uses role controls. This table cannot
isolate architecture. In free generation, Bit gave the exact equation on
65/100 one-digit additions. Asking in different words reduced this to
3/100. With both numbers in 10–19 the score was 0/100. Familiar grammar
and examples can explain much of the first score.

## How the model works

[The binary transducer](model.py) multiplies a 256-dimensional feature by
a learned vector for each phase and observed bit. The running predictive
feature starts from a projection of the slow network. A dot product with
the current probe gives one Bernoulli logit. Only already observed bits
enter a prediction. At the end of a frame the product of all eight
factors provides the next slow input. An orthogonal Walsh initialization
allows exact conversion of the input embeddings. The output conversion
fits a regularized least-squares map to the teacher's conditional
log odds on 262,144 training frames.

Parallel training enumerates 256 input products and 255 prefix probes,
then gathers eight causal logits. This is a computational shortcut.
[Tests](../test_dialogue.py) compare predictions and gradients with serial
bit updates. Greedy bit decisions need not yield the most likely byte.
Byte 1 marks a new conversation, 2 begins a user turn, 3 begins a
reply and 4 ends it. A projection at layer two stays fixed during a
reply. The four two-anchor states and this projection total 4,608 FP32
values, or 18 KiB per conversation, excluding fast features and copies.

[A learned controller](memory.py) assigns probabilities to idle, three
writes, close and three reads. It runs at every frame. Reads can start
only during answers. Writes commit only on the user side. There are
three registers of at most 32 bytes each and one provisional capture.
A controller choice must exceed 0.5. No inference function looks up a
question or inserts a templated response. Event labels, occupancy and
copy completion are supervised during designated training exercises.
[Teacher-forced scoring](feedback.py) recomputes these signals from
the predicted events, with causal feedback until the trace settles.

When a read starts, the output combines a point mass on the saved bits
with the ordinary predictive distribution. Let `p` be the read
probability capped at 0.95, `L = log(p/(1-p))`, `s` the sign of the
next saved bit and `z` the ordinary logit. Compute
`L' = L + softplus(-s z)` and `z' = z + s softplus(L')`.
After a match use `L'` as the new odds in log space. On a mismatch or
the last bit, retire that read. The mixture assigns at least `1-p`
times the underlying probability to each string on the same trace.
The excess loss per read is bounded by `log₂(20)` bits. Different
subsequent controller decisions or feedback can break a comparison
against running the entire model with memory disabled.

Related work includes [MambaByte](https://arxiv.org/abs/2401.13660),
[Neural Turing Machines](https://arxiv.org/abs/1410.5401),
[hierarchical language models](https://proceedings.mlr.press/r5/morin05a.html)
and [bit prediction in compression](https://mattmahoney.net/dc/nn_paper.html).
These experiments establish no priority claim for recurrence, bit
prediction or external memory.

## Four million bytes with a stored name or code

[First experiment](../results/bit/long.json). After each of eight
introductions a Blackwell GPU processed the same four million ordinary
WikiText training bytes. Write decisions stayed enabled. All eight
values remained stored, yet no delayed answer contained the right value.
A new question boundary, damping the slow state or restarting it while
keeping the slots each scored 0/8. Processing the gap took about 1.3 s
per pair of active and muted sessions after warmup. This measurement
includes event replay and excludes introductions and generation.
The GPU benchmark retains intermediate event scores for the passage.

[Turn intervention](refresh.py). On an explicit new user turn, try
`h ← r h + (1-r) μ[m]`. The mean `μ[m]` comes from 64 training prefixes
for each nonempty occupancy pattern of the name and code slots. It
uses neither the stored text nor the next question. Empty slots skip
the update. Four vectors take 72 KiB per model. At `r=0.5` the original
eight trials scored 8/8 exact, 0/8 muted and 8/8 following deliberately
swapped values. A pooled mean also scored 8/8. Asking for an absent
field gave the expected refusal 8/8 with conditional means and 4/8 with
the pooled mean. This choice of blend was exploratory.

The second passage concatenated WikiText validation and test, four
Canterbury texts and part of Calgary `book1`. The same half blend gave
5/8 exact on eight questions about two stored values at four million
bytes. We then tried smaller retention on these prompts. The following
[follow-up](../results/bit/reuse.json) uses twelve other introductions,
twenty-four new phrasings and twelve unrelated questions.

| Fraction of continuous state retained | Exact / 24 | Unrelated prompts with a register read / 12 |
| ---: | ---: | ---: |
| 1 | 0 | 0 |
| 0.5 | 7 | 3 |
| 0.125 | 19 | 3 |
| 0 | 20 | 3 |

Zero retention uses the calibrated mean. The prior can discard useful
history, and a question about programming can trigger a saved code.
**Do not store secrets.** These probes measure routing to short values
saved before a long passage. They do not test recall of arbitrary facts
inside the passage.

### Reusing a common passage

[SharedPassage](reuse.py) binds a CPU trace to a checkpoint, bytes,
runtime, tile boundaries and snapshot hashes. Inside an uninterrupted
user turn, saved values cannot influence the neural update. If all
4,096 recurrent FP32 values match bit for bit, the turn projection is
zero and neither session has a pending write, the remainder of the
same deterministic scan has the same write decisions. A shortcut also
requires no committed writes on the reference tail and a settled final
state. The implementation preserves each caller's own slots and signs
of cleared zeros. A new frame is required before prediction. On a
miss it scans to the next cut or the end.

Eleven introductions matched at 32,768 bytes and one at 65,536. A
separate full run of that last case differed from the reference in
3,730 recurrent values at the start. It matched exactly at all six
recorded cuts from 65,536 to four million. Twelve replies and their read
and write counts agreed with the shortcut. This also illustrates how
the slow state can forget an earlier fact completely. The two full
two-thread CPU passes took 587 and 650 s. The final cache run took
6.94 s to initialize and a median 3.32 s per matching prefix. Machine
load varied. A different new passage still requires a full scan.

## Training and evaluation

[Measurements and source hashes](../results/bit/dialogue.json) cover
[Everyday Conversations](https://huggingface.co/datasets/HuggingFaceTB/everyday-conversations-llama3.1-2k)
and four [Smol SmolTalk](https://huggingface.co/datasets/HuggingFaceTB/smol-smoltalk)
shards. The loader kept 443,720 public training conversations totaling
1,567,198,455 bytes with role markers. Its hashes assign the longest
normalized user turn to a split and remove duplicate dialogues. Other
turns or similar examples may overlap. Evaluation uses 19 Everyday
and 1,116 Smol conversations. Role-marked exercises and 160,000 plus
60,000 tagged memory examples supplement the public data. The final
path sampled 1,597,440,000 regular dialogue targets counting repeats,
plus 16 paired answers per relevance update and 26,214,400 WikiText targets.

On 3,323,329 Smol test assistant bytes in independent 256-byte windows,
the initial WikiText model scored 2.9787 BPB. After ordinary dialogue
training it scored 1.0301. At matched continued training the byte and
bit models scored 1.1021 and 1.1534. The plain turn and register models
later scored 1.0495 and 1.0493. More public data reached 1.0007. The
relevance objective raised this to 1.0036 and broadened copy training
to 1.0052. In [the prompt swap test](evaluate.py) the relevance objective
increased the mean gap from 0.212 to 0.453 BPB yet reduced the number
of favored correct prompts from 1,085 to 1,079 out of 1,115. The last
model favored 1,086. These tests use checkpoints seen during development.

### Reproduction from the repository root

Start with the [byte model and inputs](../gpu/README.md#reproduce).
Use a new scratch directory, pyarrow, CUDA PyTorch, Triton and
Safetensors. Wall time limits below can end training early. Check the
reported final steps. To run the paired controls, substitute `byte`
for `binary`, `binary2` for `turn` or `plain` for `span` with the same
initial checkpoint. Give each control a separate output directory.

```sh
python -m recurrent.dialogue.data dialog --extended
python -m recurrent.dialogue.lessons dialog
python -m recurrent.dialogue.broaden broader
train_stage() {
  python -m recurrent.dialogue.train --stage "$1" --input dialog --output "$1" --initial "$2" --seconds 1800
}
train_stage early wide/wide-retuned-37.safetensors
train_stage full early/step-4000.safetensors
train_stage binary full/step-28000.safetensors
train_stage turn binary/step-8000.safetensors
train_stage fresh turn/step-10000.safetensors
python -m recurrent.dialogue.span_train --input dialog --initial fresh/step-12000.safetensors --mode span --output span --seconds 600
python -m recurrent.dialogue.span_train --input dialog --initial span/step-8000.safetensors --mode expand --steps 32000 --seed 583 --output expand --seconds 1800
python -m recurrent.dialogue.contrast --input dialog --initial expand/step-32000.safetensors --output contrast --seconds 600
python -m recurrent.dialogue.span_train --input dialog --initial contrast/final.safetensors --mode broaden --lessons broader --steps 2500 --seed 661 --output broaden --seconds 600
model=broaden/step-2500.safetensors
python -m recurrent.dialogue.evaluate --input dialog --output scores.json broaden="$model"
python -m recurrent.dialogue.challenge "$model" --output core.json
python -m recurrent.dialogue.challenge "$model" --disable --output muted.json
python -m recurrent.dialogue.stress "$model" --output stress.json
python -m recurrent.dialogue.reasoning --model "$model" --base wide --output reasoning.json
python -m recurrent.dialogue.arithmetic "$model" equations.json
python -m recurrent.dialogue --checkpoint "$model" --prompt "My name is Ruth." --prompt "What is my name?"
python -m recurrent.dialogue.export --checkpoint "$model" --output bit.html
```

The offline page contains all weights. Add `--simd` with a wasm32
Clang and wasm-ld for the faster kernel. In a local Chromium check 17
greedy replies agreed with Python on each of four passes, two per
engine. Other prompts, devices and sampling modes can differ. For
the optional public history demo, add `--passage independent` after
running the CPU passage test below. The page restores measured state
and generates each answer after the question arrives.

```sh
python -m recurrent.gpu.bit_speed --model fresh/step-12000.safetensors --text inputs/train --output bit-speed.json
python -m recurrent.gpu.long_memory --model "$model" --text inputs/train --output long.json --boundaries --snapshots snap
cp long.json snap/long.json
python -m recurrent.dialogue.recover --model "$model" --source snap --output paired.json
python -m recurrent.dialogue.passage --model "$model" --inputs inputs --book book1 --output independent
python -m recurrent.dialogue.passage --model "$model" --inputs inputs --book book1 --output verification --name 'Nita Larkin' --code SR04-63
python -m recurrent.dialogue.recover --model "$model" --source independent --output independent.json --independent
python -m recurrent.dialogue.reuse --model "$model" --inputs inputs --book book1 --source independent --verification verification --output reuse.json
python -m pytest -q recurrent/test_dialogue.py recurrent/test_bit_evidence.py
```
