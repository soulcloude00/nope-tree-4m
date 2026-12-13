# How often should a recurrent byte model update its full memory?

This is a separate experiment from the Qwen and Gemma work. Each language
model learns next-byte prediction from scratch. A byte is one of 256 possible
output symbols. The supervised [record reader](README.md#transferring-unfamiliar-field-names)
is evaluated separately.

The main results are the [matched L4 comparison](#experimental-controls),
[CPU measurements through 100M parameters](#what-changed-at-larger-sizes)
and the [two-architecture test of multiple matches](#multiple-matches-on-matched-checkpoints).
The [cumulative loss guarantee](#combining-the-two-ways-to-weigh-a-match)
covers probability assignments on an observed stream. No test here
establishes a general conversational advantage.

## Experimental controls

All [six runs](results/rate_ablation.json) used one NVIDIA L4, PyTorch 2.9.1
and BF16 autocast. Each received the same seed-37 initialization recipe and
3,200 batches of 32 random 256-byte WikiText-2 training windows. The CPU
sampler used seed 1037. The first input hash and final generator state match
across runs. That is 26,214,400 next-byte targets sampled with replacement
from 10,914,845 training bytes. Each model saw substantially less distinct
text than a production language model.

The reference models have four width-512 blocks. The Transformer has 16
heads per layer and a 256-byte causal attention window during streaming.
All models use the same phrase memory. The rolling index keeps 2,048 bytes.
Longer eight- and sixteen-byte matches can add a softer update. The main table
uses no output calibration. All runs use AdamW with a peak rate of 0.001,
5% warmup, cosine decay, weight decay 0.05 and gradient norm clipping at 1.
We report the last step.

A reset score uses disjoint 256-byte windows. Continuous scores keep state
through the whole split. Lower bits per byte is better. Seconds include
building the index, forward computation and scoring all 1,287,655 test targets.
The first Transformer implementation recomputes the overlapping receptive
field at chunk boundaries. The [cache comparison](#cached-attention-and-a-second-readout)
addresses this timing bias.

| Network | Parameters | Training seconds | Reset test | Continuous validation | Continuous test | Correct | Test seconds |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Single-rate recurrent | 11,150,848 | 156.96 | 1.7186 | 1.5452 | **1.5489** | 890,662 | 4.77 |
| Transformer with overlap | 11,148,800 | 107.01 | 1.7619 | 1.5874 | 1.5911 | 878,489 | 8.15 |
| Every four bytes, raw | 11,165,952 | 128.37 | 1.9090 | 1.7029 | 1.7052 | 853,332 | 7.46 |
| Every four bytes, error | 11,165,952 | 130.24 | 1.9039 | 1.6968 | 1.7010 | 854,959 | 7.57 |
| Adaptive, raw | 11,165,952 | 148.43 | 1.8766 | 1.6769 | 1.6792 | 859,771 | 8.50 |
| Adaptive, error | 11,165,952 | 143.72 | 1.8701 | 1.6727 | 1.6764 | 860,149 | 8.77 |

The adaptive grouping rule improved both grouped variants. Adding forecast
errors gave a smaller improvement in both comparisons. Compute per example
changes with the grouping rule. The best grouped model still cost 0.1275
more bits per byte than ordinary recurrence and took longer to score the
stream. Its dynamic group count synchronizes the device once per chunk.
We have one seed at this size. The older 360,960-parameter three-seed result
is [reported separately](README.md#keeping-selected-distant-reads).

## A clock driven by observed forecast errors

The [two-rate model](two_rate.py) runs a small recurrent encoder and decoder
on every byte. Only completed groups enter a larger stack. The local encoder
and decoder have width 128 in the 11M experiment. The slow stack has four
width-512 layers. Its output is held constant until another group closes.

Let $p_{t-1}$ be the local forecast made before observing $x_t$ and
$e_t$ the one-hot vector for that observation. Initialize the first forecast
to uniform. After observing $x_t$ compute

$$b_t = \lVert e_t-p_{t-1}\rVert_2^2,\quad
a_t = 64 + \operatorname{round}(384 b_t),\quad
N_t = \left\lfloor \frac{\sum_{i=1}^t a_i}{1024}\right\rfloor.$$

This is the multiclass Brier loss. If the distribution is calibrated, the
conditional expectation of $b_t$ is $1-\lVert p_{t-1}\rVert_2^2$. Since
$0\le b_t\le 2$, at most one group closes per byte and a group lasts at most
16 bytes. A fixed clock sets $a_t=256$. Integer accumulation keeps the
clock phase across arbitrary stream boundaries. Forecasts near a rounding
threshold may produce different boundaries at different precisions.

With a bias-free local projection $W$ applied to normalized feature $h$,
the error vector passed to the slow stack has a useful interpretation.

$$r_t = W^\top(e_t-p_{t-1})
      = -\nabla_{h_{t-1}} \mathrm{CE}(W h_{t-1}, x_t).$$

This equality holds for the local softmax at positions with a prior
forecast. The first position uses the uniform prior. For a group $G$
ending at $t$, the input to the large stack is a learned projection of

$$[h_t,\sqrt{3d/|G|}\sum_{i\in G} r_i].$$

Here $d$ is the fast width. The raw control uses $W^\top e_t$ in place
of the error. The forecast probabilities are detached in the grouping and
error paths. The loss adds 0.15 times the local next-byte cross entropy
to the decoder loss. Training objective values therefore differ in meaning
across architectures. Evaluation uses only decoder predictions.

The group that closes at $t$ can affect the prediction of $x_{t+1}$. An
open group carries its partial sum, length and clock phase. In a padded
batch, finished sequences use identity transitions for unused slow steps.
[Tests](test_two_rate.py) perturb future bytes, split streams at arbitrary
positions, exercise unequal group counts and compare the error projection
with automatic differentiation.

## Cached attention and a second readout

For a projected value $v_t$ and retention $f_t$ the ordinary recurrent
state is $h_t=f_t h_{t-1}+(1-f_t)v_t$. A second candidate restarts the
same update from the previous projected value.

$$q_t=f_t v_{t-1}+(1-f_t)v_t
    =h_t+f_t(v_{t-1}-h_{t-1}).$$

Use zero for both initial values. The experimental output before the final
linear projection is

$$o_t = \operatorname{SiLU}(g_t)h_t -
        \operatorname{SiLU}(-g_t)q_t
      = g_t[\sigma(g_t)h_t + \sigma(-g_t)q_t].$$

The bracket is a convex combination in each channel. Positive logits favor
the full state. Negative logits favor the last two inputs. The state
propagated to the next step remains $h_t$. This adds one stored value
vector per layer and no learned parameters. The signed control replaces
$q_t$ with $h_t$, yielding $g_t h_t$. The original network uses
$\operatorname{SiLU}(g_t)h_t$.

The cached Transformer keeps up to 255 earlier keys and values per
layer. Keys are stored before rotation. Both queries and keys rotate with
respect to the start of the retained window. The [tests](test_boundary.py)
compare every output to full-window computation in FP32 and verify the
retained storage. BF16 rebasing can change logits slightly.

[Readout comparison](results/readout_ablation.json) with one training seed.
The ordinary row comes from the six-run experiment. On the same trained
Transformer in this comparison, overlap scored 1.591078 in 8.16 seconds
and caching scored 1.591061 in 4.06 seconds. The cached result is the
relevant timing control.

| Readout | Training seconds | Validation | Test | Correct | Test seconds |
| --- | ---: | ---: | ---: | ---: | ---: |
| Ordinary SiLU | 156.96 | 1.545174 | 1.548936 | **890,662** | 4.77 |
| Signed | 156.99 | 1.552325 | 1.555615 | 889,493 | 4.57 |
| Two memory lengths | 186.45 | **1.544763** | **1.546885** | 890,091 | 4.99 |
| Cached Transformer | **106.98** | 1.587390 | 1.591061 | 878,451 | **4.06** |

The two-length readout reduced test loss by 0.002051 bits per byte
relative to ordinary recurrence while losing 571 top predictions and
taking 0.21 seconds longer. The validation advantage was only 0.000411.
Changing the gate alone to a signed product increased loss. All three
recurrent models had lower loss than the cached Transformer. The best
readout depends on the metric. The small gap warrants replication on
independent training seeds.

We also measured network execution for 65,536 observed bytes in chunks
of 2,048, followed by 64 one-byte calls. We warmed up once and report
the median of three repeats. All inputs, including the tail, are given
to the model. Index construction, sampling, calibration and transport are
excluded. The ordinary network used fresh weights for this **timing only**
because the first job retained metrics alone. Other rows used trained weights.

| Readout | Prefix bytes/s | One-byte calls/s | Milliseconds/call |
| --- | ---: | ---: | ---: |
| Ordinary, timing only | 290,359 | 344.7 | 2.90 |
| Signed | 281,990 | 338.4 | 2.95 |
| Two memory lengths | 263,180 | 276.1 | 3.62 |
| Cached Transformer | 342,384 | 219.2 | 4.56 |

The ranking changes with the workload. The cached control leads on parallel
prefix processing. The trained two-length model processed 26% more one-byte
calls per second in this PyTorch implementation. The cache implementation
rotates its retained keys again on each call. Optimized inference kernels
may change both comparisons. These rates describe **bytes** and cannot be
read as tokens per second or interactive response latency.

## Calibrating a proposed byte

The [streaming reader](stream.py) can propose a single byte $c$ from an
earlier suffix. The neural network already receives the reader's embedding.
The [online calibrator](posterior.py) asks whether to adjust the **output**
distribution again. It starts fresh on every stream and uses no labels from
the future. Let $p$ denote the network probability of $c$.

* An expert adding $a$ to the candidate logit has likelihood ratio
  $\exp(a)/Z$ on a hit and $1/Z$ on a miss, with $Z=1+p(\exp(a)-1)$.
* An expert moving a fraction $m$ of the distribution to $c$ has hit ratio
  $1-m+m/p$ and miss ratio $1-m$.

There are 11 logit changes, including zero, and nine positive copy masses.
A bin depends on suffix width (2, 4, 6, 8 or 16), original probability
(breaks at $1/64$ and $1/4$) and whether $c$ is a digit. Each bin starts
with half its prior on the unmodified network and $1/38$ on every other
expert. Forecasts use the current posterior. After observing the actual
next byte, multiply each weight by the corresponding likelihood ratio and
normalize. An exclusive prefix sum in log space implements the same order
on a block. At a chunk boundary, keep the last forecast pending.

Let $H$ and $M$ denote the posterior means of the hit and miss ratios.
The complete mixture can be evaluated by adding $\log H-\log M$ to one
logit because every other outcome shares the same factor $M$.

### A cumulative loss guarantee

Within one bin, let $P_j$ be the product of expert $j$'s conditional
probabilities for the outcomes assigned to the bin. The product of the
mixture's sequential predictions telescopes to $\sum_j \pi_j P_j$.
It is at least $\pi_j P_j$ for each expert. Taking negative base-two
logarithms bounds extra cumulative loss relative to that expert by
$-\log_2 \pi_j$. The bin assignment may depend on the entire past
including the current input, provided the next byte is still unseen.

There are at most 30 active bins. In exact arithmetic the total excess
loss over the unmodified predictor cannot exceed **30 bits per stream**.
The fixed output rule selects zero tilt on local reads and masses 0.10
and 0.35 for widths eight and sixteen. That choice is constant within
each bin and is among the experts, giving an excess bound of at most
$30\log_2(38)$ bits against it. Every reset restarts the bound.
These guarantees concern log loss on one fixed observed sequence.
They place no bound on the number of changed top predictions, generated
answers or the cost of processing the stream.

See [the direct probability check](test_posterior.py) for a comparison
against the explicit mixture of full distributions, chunked inference,
future mutations and independent continuations.

## Weighing all matches by how much the predictor expected

One previous successor throws away information when similar phrases
continue in several ways. The [second memory](continuation.cpp) uses a
sparse distribution over earlier successors. It can sit directly on the
network or on the calibrated probabilities above. It keeps exactly the
same network weights. In this section $p_i$ denotes the distribution
supplied to this memory **before** the memory adjusts it, after byte $i$.

After position $t$, look up prior successor positions $j\le t$ whose
preceding four bytes match the latest four bytes. Let $L_j$ be the
longest matching suffix ending at $t$ and $j-1$, capped at 64. For each
possible start of a copy, accumulate

$$R_{t,k}=\prod_{i=t-k+1}^{t}
\frac{7/8}{\max(p_{i-1}(x_i),1/256)},\qquad
E_{t,L}=\sum_{k=4}^L R_{t,k}.$$

The numerator discounts longer copies. A surprising byte contributes a
larger factor than a predictable byte. A lower bound on each probability
limits the influence of one very unlikely observation. The score is a
heuristic inspired by likelihood ratios. Clipping, overlapping matches,
bounded search and the length discount preclude interpreting it as the
posterior probability of a true copy. The first byte uses a uniform prior.

Weight a location by $w_j=\sqrt{E_{t,L_j}/(t+1-j)}$. Normalize the sums
of weights for each successor byte $x_j$ to get a distribution $q_t$.
The **length control** substitutes $2^k$ for $R_{t,k}$, keeping the same
candidate search, recency factor, smoothing and online update. All
probabilities come from the current stream. Evaluating each $E_{t,L}$
once lets all matching locations share the same prefix calculation.

The memory searches at most 24 earlier locations in the four-byte hash
bucket, verifies every byte and discards any match outside the rolling
history. A collision can displace an older candidate. It cannot authorize
a false match. For a history of $N$ bytes the three arrays use
$5N+4\lfloor N/4\rfloor$ bytes plus fixed state and allocation overhead.
For $N=4{,}000{,}000$ this is about 24 MB **in addition to** the original
phrase index. A history of log probabilities is needed for only 64 bytes.
At fixed search caps the update cost is bounded independently of stream
length. The prototype uses 32-bit positions and stops before overflow.

With a nonempty match, mix $(1-m)p_t + m q_t$. We use the same nine
positive masses as above plus zero, with half the prior on zero. There
are 48 bins from eight bands of maximum suffix length, three probability
bands for the modal byte of $q_t$, and a split at $\max q_t=0.75$.
Each bin has independent posterior weights. On observing $y=x_{t+1}$,
expert $m$ has likelihood ratio $1-m+m q_t(y)/p_t(y)$. Linearity lets us
replace all masses by their posterior mean $\bar m$ at prediction time.
For each byte $c$ with positive $q_t(c)$ add

$$\log\!\left(1+\frac{\bar m q_t(c)}{(1-\bar m)p_t(c)}\right)$$

to the input logit. Leave all other logits alone. Softmax gives the
mixture exactly. With no match the entire distribution is unchanged.
The argument above gives an excess loss bound of 48 bits per stream
against the input predictor. With both stages the bound relative to
the original predictor is 78 bits per stream in exact arithmetic.

[Independent tests](test_continuation.py) enumerate all legal locations,
mix the ten complete distributions explicitly and compare all 256
probabilities. Cases include wraparound, hash collisions, very unlikely
bytes, future perturbations, different chunk sizes and independent forks.

## Combining the two ways to weigh a match

On the 360,960-parameter checkpoint, information weighting beat length on
WikiText-2 validation and test. It lost to length on **every one** of the
11 files in the [Canterbury Corpus](https://corpus.canterbury.ac.nz/descriptions/).
That reversal motivated the following comparison. Both datasets informed
development. Their results for the combined predictor are retrospective.

Consider a fixed prefix. There are two predictors $L,I$ above, each of
which already chooses its copy mass online. Their likelihoods are scored
on the same observed bytes. Give the input network prior probability
$1/2$. Divide the remaining probability evenly between two models.

* A global decision chooses one predictor for the whole stream, with
  equal prior probability for either.
* Independent decisions choose a predictor in each of the eight match
  length bands, giving equal prior probability to all $2^8$ assignments.

This is a distribution over 259 labeled choices, including assignments
that coincide with one of the global decisions. An independent choice
can prefer one rule for short contexts and the other for long runs.
The global choice needs less evidence when the same rule works everywhere.

Let $b_t$ denote the band at time $t$. Maintain eight numbers
$D_b=\sum_{t:b_t=b}\log(I_t(y_t)/L_t(y_t))$ over previously revealed
outcomes $y_t$, plus $A=\sum_t\log(L_t(y_t)/p_t(y_t))$. Use natural logs.
No match contributes zero. Divide all component likelihoods by that of
$L$. The marginal likelihoods of the two models reduce to

$$Z_G=\tfrac12(1+\exp(\sum_b D_b)),\qquad
  Z_B=\prod_b \tfrac12(1+\exp(D_b)).$$

With $\sigma$ denoting the logistic function, the probability of using
the additional memory and the conditional probability of choosing $I$ in
the current band $b$ are respectively

$$u=\sigma(A+\log((Z_G+Z_B)/2)),\qquad
  v=\frac{Z_G\sigma(\sum_j D_j)+Z_B\sigma(D_b)}{Z_G+Z_B}.$$

Predict $(1-u)p_t+u[(1-v)L_t+vI_t]$. Both suffix predictors use the same
candidate locations. Each byte requires one shared search and one sparse
adjustment. The selector adds nine scalar accumulators to the two sets
of copy-mass posteriors. The full additional memory occupies 24,013,520
bytes on the measured CPU build, including the index. There is no table
of 259 full networks.

From the prior probabilities the total loss of this predictor exceeds

* the input network's loss by **at most one bit**,
* either global rule's loss by **at most three bits**, and
* any fixed assignment of rules to bands by **at most ten bits**.

All three inequalities hold simultaneously at every prefix in exact
arithmetic. When the input is itself calibrated, add its bound to
compare with the original network. The proof uses only priors and
causality. It gives no bound on the number of individual errors.
The [enumeration test](test_continuation.py) updates all 259 likelihoods
directly and checks predictions and accumulated loss against the compact
implementation.

## A second recurrent cell

The [lattice variant](model.py) keeps the retention $f$ but changes both
the state update and the signal available for output. Put
$s=\sqrt{(1-f)(1+f)}$ in each coordinate and use

$$h_t=f h_{t-1}+s v_t,\qquad r_t=f v_t-s h_{t-1}.$$

This two-by-two rotation satisfies
$h_t^2+r_t^2=h_{t-1}^2+v_t^2$. Consequently
$h_T^2+\sum_t r_t^2=h_0^2+\sum_t v_t^2$ even with changing retention.
The identity applies to this internal pair before output gating.
The complete language model can lose information. In particular the
next step inherits only $h_t$.

The complementary output is recoverable as $r_t=(v_t-s h_t)/f$.
Division is well conditioned because $f\ge1/2$. We can therefore use
the same parallel scan without a second state, delay buffer or projection.
The normalized control reads out $\operatorname{SiLU}(g_t)h_t$.
The experimental readout uses
$\operatorname{SiLU}(g_t)h_t-\operatorname{SiLU}(-g_t)r_t$.
Both have the same initialization and parameter count. Tests cover the
inverse rotation, conservation across 71 steps, saturated gates, finite
gradients and agreement with sequential updates.

### Predicting with the sensitivity to forgetting

The second state in the `sensitivity` readout answers a local question.
Holding the projected inputs and retention sequence fixed, how would this
summary change if we adjusted retention at every prior step? Apply the same
scalar shift $a$ to every $\operatorname{atanh} f_t$ in a channel. A version
that also works at $f_t=1$ is

$$u=\tanh a,\quad f_t(a)=\frac{f_t+u}{1+u f_t},\qquad
s_t(a)=\frac{s_t\sqrt{1-u^2}}{1+u f_t}.$$

This change preserves $f_t(a)^2+s_t(a)^2=1$ and has derivatives $s_t^2$
and $-s_t f_t$ at zero. Differentiate the normalized recurrence with
respect to $a$, using $j_t=-\partial_a h_t(0)$ and a zero initial state.

$$j_t=f_t j_{t-1}-s_t^2 h_{t-1}+s_t f_t v_t
     =f_t j_{t-1}+s_t r_t.$$

Thus the sensitivity is another ordinary scan, driven by the complementary
output of the first rotation. The sign convention makes its new input
positive when the current projection dominates. The two derivatives
hold the block's input projections fixed. They do not differentiate
the rest of the network or apply a gradient update at inference time.

With $z_t=f_t r_t-s_t j_{t-1}$, two rotations give the sharper conservation law

$$h_T^2+j_T^2+\sum_t z_t^2=h_0^2+j_0^2+\sum_t v_t^2.$$

The actual output is $\operatorname{SiLU}(g_t)h_t-
\operatorname{SiLU}(-g_t)j_t$. This uses no additional projections.
It doubles state storage in the mixer from one vector to two and
requires two scans in training. With three width-96 blocks in FP32
the two vectors take 2,304 bytes total, excluding the separate phrase
index, weights and activations. [Tests](test_boundary.py) differentiate
the single-state scan independently, compare values with serial rotations,
and verify the energy identity for changing and saturated retention.

### Choosing a memory length at read time

The [two-anchor derivation](retuning.md) generalizes the sensitivity
calculation. A query can ask what the normalized state would have been
if all past retention gates had been shifted by a common amount.
Two independent parallel recurrences approximate that read. The proof
gives an exact residual and a worst-case bound with no assumption of
stationary gates. It concerns a single channel and fixed layer inputs.
[Six trained networks and seven frozen readouts](retuning.md#what-changes-on-held-out-text)
test whether improving the approximation also improves language modeling.

## What changed at larger sizes

We trained the 100,039,040-parameter model from scratch on one L4 with
a width-192 fast path and six width-1,280 slow blocks. Its peak learning
rate was 0.0005. The same 26,214,400 prediction targets give just **0.26
sampled training targets per parameter**. The training loop took 388.82
seconds and peak PyTorch allocation was 4.03 GB. That time measures
training. Inference uses the saved weights. It can still repeat phrases
and fail simple factual continuations.

We rescored [retained checkpoints](results/scaling.json) on one CPU
thread in FP32 with [the native index](reader.cpp). The estimates differ
slightly from L4 BF16 scores. Each CPU split begins with empty memory.
All output rules use the same neural activations. The raw column includes
the original phrase update inside the network. The fixed and adaptive
columns additionally calibrate a single candidate at the output.

| Checkpoint | Adaptive validation | Raw test | Fixed test | Adaptive test | Adaptive correct | Change from fixed |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 361K ordinary | 1.72470 | 1.75673 | 1.73623 | 1.72559 | 846,983 | +868 |
| 11M two memory lengths | 1.52276 | 1.54684 | 1.53079 | 1.52273 | 893,391 | 0 |
| 11M signed | 1.52966 | 1.55554 | 1.53985 | 1.53043 | 892,404 | −257 |
| 100M two-rate | 1.58443 | 1.61079 | 1.59753 | 1.58555 | 881,057 | +979 |

The 100M model completed 393,916 groups in the test split, about 3.27
bytes per slow update. More parameters helped within the grouped family.
The 11M single-rate readouts still led on held-out loss. Architecture,
learning rate, training device and precision can differ across sizes.
This is a small-data feasibility test with one seed. It does not establish
a scaling law. The CPU wall times include variable background load and
are retained for auditing only.

### Matched 11M runs on CPU

Three [CPU-trained networks](results/local11m.json) share the same
26,214,400 sampled WikiText-2 targets, seed 37, four width-512 blocks,
learning rate 0.001, phrase memory and evaluation code. The Transformer
uses cached keys and values with a 256-byte causal window. The grouped
model has a 128-wide fast path and adaptive boundaries. We use the final
step and score every byte after the first on each split.

| Model | Parameters | Raw validation | Raw test | Mixture validation | Mixture test | Correct with mixture |
|---|---:|---:|---:|---:|---:|---:|
| Ordinary recurrence | 11,150,848 | 1.54597 | 1.54837 | 1.48261 | 1.47671 | 905,352 |
| Cached Transformer | 11,148,800 | 1.58581 | 1.58952 | 1.52349 | 1.51727 | 894,976 |
| Two-rate recurrence | 11,165,952 | 1.67237 | 1.67582 | 1.59144 | 1.58258 | 881,753 |

Ordinary recurrence led by 0.04056 bits per byte and 10,376 correct
test predictions over the attention control with the same output rule.
The grouped model was worse on both counts. Different CPU thread counts
during training and concurrent jobs preclude a fair timing comparison
across these runs. See the [paired CPU benchmark](#optional-cpu-evaluator)
for measurements on frozen recurrent weights.

## Multiple matches on matched checkpoints

We added the same extra memory to the 360,960-parameter recurrent model
and its 360,672-parameter Transformer control. Both used three width-96
blocks, FP32 CPU training with seed 37, the same sampler and a peak
learning rate of 0.003. The Transformer used cached 256-byte causal
attention in blocks of 256. Both updated the memory from the same input
bytes and reset their state at the start of each split.

[Results](results/continuations.json) on WikiText-2. Loss is in bits per
byte. The length, information and combined columns operate directly on
the original predictor. Applying the single-match calibrator first made
both combined test losses slightly worse, at 1.64956 and 1.69155.

| Predictor | Combined validation | Raw test | Length | Information | Combined | Correct, raw | Correct, combined |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Recurrent | 1.65606 | 1.75673 | 1.64978 | 1.64600 | **1.64589** | 841,151 | 866,515 |
| Transformer | 1.70036 | 1.81090 | 1.69293 | 1.68860 | **1.68848** | 826,588 | 855,871 |

The recurrent model gained 47,007 correct predictions and lost 21,643
for a net gain of 25,364. Its loss fell by 6.31%. Most of the gain
already appears with multiple matches and length weighting. On the
Transformer the combined rule has lower loss than information alone
but seven fewer correct top predictions. These are next-byte forecasts
on observed text. Neither row evaluates instruction following.

Both predictors pay for the original index and an extra index. The
combined prediction requires network scores at every prefix byte. This
can slow down prompt processing relative to a last-position-only readout.
The archived continuation timing includes producing the two comparison
outputs in the same search.

For greedy generation from a stored prefix, see [following a single
verified source](recall.md). That comparison includes revised values,
changed wording, full literal search and the cost of reusing history.

### Multiple matches through 100 million parameters

We applied the same three rules to the [retained L4 checkpoints](results/continuations_large.json)
using FP32 on CPU. The model files, test streams and single-candidate
scores match [the earlier scale comparison](results/scaling.json).
The multiple-match rules start with the original neural predictions.
The combined validation and all test losses are bits per byte.

| Readout | Combined validation | Raw test | Length | Information | Combined | Gained | Lost |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Two memory lengths, 11M | 1.48368 | 1.54684 | 1.47850 | 1.47641 | **1.47635** | 28,809 | 13,818 |
| Signed, 11M | 1.48791 | 1.55554 | 1.48372 | 1.48183 | **1.48177** | 28,346 | 13,569 |
| Two-rate, 100M | 1.53213 | 1.61079 | 1.52787 | 1.52573 | **1.52557** | 37,164 | 17,436 |

The gain and loss counts compare top predictions for the combined
and original models on the same 1,287,655 targets. The 11M two-length
model improved from 890,099 to 905,090 correct answers. Information
weighting on its own had **56 more correct** than the combination.
The 100M model improved from 876,940 to 896,668. This gain is larger
but still leaves it behind the smaller network. Architecture and scale
both change in that comparison. The multiple-match improvement survives
at this training budget, with no basis for extrapolating a scaling law.

## How well does the memory transfer to other files?

The [Canterbury](results/canterbury.json) and [Calgary](results/calgary.json)
runs use the small checkpoints and all bytes in the selected files. These
[corpora](https://corpus.canterbury.ac.nz/descriptions/) include source
code, prose and binary data. We used all 11 Canterbury files, then chose
the standard Calgary list excluding `pic`, which has the same digest as
Canterbury's `ptt5`. The additional `paper3` to `paper6` in the download
are outside that list. We chose the 13-file Calgary transfer test before
seeing those scores. Each file begins with empty state. Its first byte
is given. The table weights files by the number of remaining bytes.

| Corpus and checkpoint | Predictions | Raw | Length | Information | Combined | Adaptive then combined | Correct, combined |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Canterbury recurrent | 2,810,773 | 10.48617 | 3.14861 | 3.20146 | 3.14673 | 3.10160 | 1,929,233 |
| Canterbury Transformer | 2,810,773 | 10.61773 | 3.03958 | 3.09231 | 3.03755 | 2.99601 | 1,928,292 |
| Calgary recurrent | 2,628,393 | 5.66744 | 3.40302 | 3.45728 | 3.40302 | 3.20178 | 1,531,657 |
| Calgary Transformer | 2,628,393 | 5.76629 | 3.45834 | 3.51302 | 3.45834 | 3.25098 | 1,529,752 |

For both backbones, the combined memory reduced loss and increased the
number of correct predictions on each of the 24 files relative to the
same network without output calibration. Simple length weighting had
lower loss than information weighting on every file for both models.
The recurrent model with the combined rule had lower loss than the
Transformer on 8 of 11 Canterbury files and 12 of 13 Calgary files.
The Transformer still won the byte-weighted Canterbury loss.

The raw text networks sometimes assign extremely small probabilities to
binary data. Even the combined predictor used 12.33 bits per byte on
Calgary's `geo` with the recurrent model. Uniform probabilities cost only
eight. These are model log losses. They exclude transmitting the model
and the first byte and do not measure the size of an encoded file.

## Optional CPU evaluator

[Native](inference.py) reads the FP32 weights of a frozen single-rate
recurrent tree model directly. [C++](inference.cpp) dispatches matrix
operations to CBLAS and advances the channel states in sequence. It
supports one independent byte stream at a time per caller, including
a prefix copy or reversible follow-up and the same optional calibrated
predictors. It does no quantization. The regular tensor implementation
remains the default. Different summation orders can change the top
choice at a near tie, then diverge during generation.

On macOS build and run the checks from the repository root. For a Linux
build with OpenBLAS development headers use `-lopenblas` in place of
`-framework Accelerate`. Build the local library from trusted sources.
It runs inside the Python process.

```sh
mkdir -p recurrent/local
c++ -std=c++17 -O3 -fno-math-errno -fPIC -shared recurrent/reader.cpp \
  recurrent/continuation.cpp recurrent/inference.cpp -framework Accelerate -o recurrent/local/native.so
RECURRENT_INFERENCE=recurrent/local/native.so RECURRENT_READER=recurrent/local/native.so \
  RECURRENT_CONTINUATION=recurrent/local/native.so python -m pytest -q recurrent
python -m recurrent.generate --native --library recurrent/local/native.so --prompt 'A river runs' --bytes 64
```

The [paired benchmark](latency.py) reads disjoint windows from the test
split. One separate window warms up both paths. Each measured pair sees
8,192 prefix bytes in blocks of 2,048, followed by 128 single-byte calls.
The next input is supplied even when the implementations disagree.
Both maintain a phrase index and return scores at every position. The
timed region excludes initialization, final concatenation, scoring the
answers, sampling and output calibration. Eight trials alternate order.
A speed ratio is the median of paired reference times divided by native
times. The calling thread's CPU time is reported separately from elapsed
time. Scheduling, load and processor choice affect both.

```sh
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 \
  python -m recurrent.latency recurrent/local/wiki37.safetensors recurrent/local/readout-boundary.safetensors \
  recurrent/local/wiki11m.safetensors recurrent/local/retuned.safetensors \
  --library recurrent/local/native.so --write recurrent/local/latency.json
```

On a shared arm64 Mac, the [paired trials](results/latency.json)
gave the following wall times per byte. The two times in each column
are medians in microseconds. Each ratio is a median of within-pair ratios.

| Checkpoint | Prefix tensor / native | Prefix ratio | Single step tensor / native | Single step ratio |
|---|---:|---:|---:|---:|
| 361K ordinary | 11.71 / 8.81 | 1.37× | 436.96 / 53.47 | 7.89× |
| 361K retuned | 21.13 / 13.33 | 1.61× | 808.17 / 58.62 | 13.08× |
| 11M ordinary | 148.85 / 134.29 | 1.07× | 2,240.92 / 1,418.33 | 1.62× |
| 11M two memory lengths | 149.41 / 117.66 | 1.26× | 2,389.97 / 1,548.58 | 1.69× |

All 266,240 top-byte choices agreed. Maximum absolute logit difference
was below 0.000032 and maximum absolute loss difference was below
0.00000034 bits per byte over the recorded segments. The retuned model
still costs more than the ordinary small model under the same native
implementation. These ratios compare two implementations of identical
checkpoints. They cannot predict speed against cached attention, other
devices or a complete voice application.

For a previously processed history, [rebuilding only the live indexes](opening.md)
can avoid passing the history through the network again.

## What this adds and what remains open

Recurrent language models, compact linear recurrences and input normalization
have extensive prior work, including [RWKV](https://arxiv.org/abs/2305.13048),
[LRU](https://arxiv.org/abs/2303.06349),
[Hawk and Griffin](https://arxiv.org/abs/2402.19427) and
[minGRU](https://arxiv.org/abs/2410.01201). The internal two-port identity
is a rotation used in [lattice filters](https://faustlibraries.grame.fr/libs/filters/).
[Orthogonal Laguerre networks](https://research.ibm.com/publications/orthogonal-laguerre-recurrent-neural-networks)
already used cascaded orthogonal filters in recurrence. Our question is
whether the sensitivity readout helps with input-dependent retention.
[Hierarchical multiscale recurrent networks](https://arxiv.org/abs/1609.01704),
[Byte Latent Transformer](https://arxiv.org/abs/2412.09871) and
[H-Net](https://arxiv.org/abs/2507.07955) explore changing the frequency
of expensive updates. Explicit delays also appear in
[delayed state space models](https://arxiv.org/abs/2607.10244).

There is prior work on [suffix models](https://arxiv.org/abs/1608.04465),
[neural caches](https://arxiv.org/abs/1612.04426) and
[Infini-gram](https://arxiv.org/abs/2401.17377).
[Context-tree weighting](https://www.cs.cmu.edu/~aarti/Class/10704_Fall16/CTW.pdf)
and [Bayesian sequence prediction](https://jmlr.org/papers/v4/hutter03a.html)
motivate the mixture analysis. The prior-weight inequality is standard.

The hypotheses tested here concern how to combine these ideas. Does
accumulated Brier error schedule useful updates driven by projected
forecast errors? Does a complementary short signal help in the opposite
branch of the output gate? Does the probability of observed matched
bytes identify useful repeats, and can sharing evidence between length
bands make that choice robust? The experiments do not establish priority
for these constructions or superiority over optimized production models.

## Reproduction

Run from the repository root after installing the dependencies. CPU
results used PyTorch 2.15.0. Supply unused output paths when training.
Checkpoints, datasets and compiled libraries stay under the ignored
`recurrent/local/` directory. The browser supports the single-rate
recurrent variants. The two-rate checkpoints run in Python.

```sh
mkdir -p recurrent/local
c++ -std=c++17 -O3 -fPIC -shared recurrent/reader.cpp recurrent/continuation.cpp -o recurrent/local/memory.so
RECURRENT_READER=recurrent/local/memory.so RECURRENT_CONTINUATION=recurrent/local/memory.so python -m pytest -q recurrent
python -m recurrent.summarize recurrent/results/*.json
```

The default 360,960-parameter model is described in the [local
demo instructions](README.md#try-a-local-continuation). The other CPU
training commands below use the same training sampler. `--recover` writes
intermediate optimizer and sampling state. Repeat the same command after
an interruption. Recovery requires an identical training recipe.

```sh
python -m recurrent.generate --train --width 512 --layers 4 --lr .001 --recover --checkpoint recurrent/local/wiki11m.safetensors
OMP_NUM_THREADS=3 python -c 'from pathlib import Path; from recurrent.generate import train; train(Path("recurrent/local/control11m.safetensors"),kind="transformer_tree",width=512,layers=4,lr=.001,recover=True)'
python -m recurrent.generate --train --width 512 --layers 4 --lr .001 --fast-width 128 --threads 2 --recover --checkpoint recurrent/local/rate11m.safetensors
python -m recurrent.generate --train --threads 1 --readout lattice --recover --checkpoint recurrent/local/lattice.safetensors
python -m recurrent.generate --train --threads 1 --readout normalized --recover --checkpoint recurrent/local/normalized.safetensors
python -m recurrent.generate --train --threads 1 --readout sensitivity --recover --checkpoint recurrent/local/sensitivity.safetensors
python -m recurrent.generate --train --threads 1 --readout retuned --recover --checkpoint recurrent/local/retuned.safetensors
```

These optional commands **incur charges**. Each call uses one L4, at
most one container, two requested CPU cores, 12 GiB of requested host
memory and zero retries. Function timeouts are 1,200 seconds for the
100M run and six-model comparison and 700 seconds for the readouts.
These are per-call limits. Workspace fees and repeated calls are separate.
The check script rejects partial architecture comparisons.

```sh
modal run --write-result recurrent/local/rate_ablation.json recurrent/modal_scale.py::ablate
modal run recurrent/modal_scale.py --compare-readouts --output recurrent/local/readout.safetensors
modal run recurrent/modal_scale.py --output recurrent/local/rate100m.safetensors
```

Use the desired subset of checkpoint paths for scoring. Add
`--texts path/to/file1 path/to/file2` to score separate byte streams
instead of the WikiText-2 validation and test splits. The model sees
the first byte and predicts each following byte exactly once. No state
is shared between files. `--adapt` uses the single-candidate calibrator.
`--continuation mixture` enables the multiple-match rule with a compiled
library. Neither changes model weights.

```sh
python -m recurrent.scale recurrent/local/wiki37.safetensors recurrent/local/wiki11m.safetensors \
  --library recurrent/local/memory.so --continuations --write recurrent/local/scaling.json
python -m recurrent.generate --checkpoint recurrent/local/wiki37.safetensors --library recurrent/local/memory.so \
  --continuation mixture --prompt 'The river flows through ' --bytes 96
python -m recurrent.stream_eval --trials --library recurrent/local/memory.so --write recurrent/local/prefix_trials.json
```

Reproduce the two external tests with local corpus copies. The ZIP archive
digests are `c44b686dfc137e74aba4db0540e5d6568cb09e270ba8f8411d2f9df24f39a1a6`
and `8193c81d3130a475fb3757aa0a141019e02171a9cc4ef936094dc2be6b2ecc5e`
respectively. Each result includes the byte count and SHA-256 of each input.

```sh
curl -fL https://corpus.canterbury.ac.nz/resources/cantrbry.zip -o recurrent/local/cantrbry.zip
curl -fL https://corpus.canterbury.ac.nz/resources/calgary.zip -o recurrent/local/calgary.zip
shasum -a 256 recurrent/local/cantrbry.zip recurrent/local/calgary.zip
unzip -j recurrent/local/cantrbry.zip -d recurrent/local/canterbury
unzip -j recurrent/local/calgary.zip bib book1 book2 geo news obj1 obj2 paper1 paper2 progc progl progp trans -d recurrent/local/calgary
for corpus in canterbury calgary
do
  python -m recurrent.scale recurrent/local/wiki37.safetensors recurrent/local/control37.safetensors \
    --library recurrent/local/memory.so --continuations --texts recurrent/local/"$corpus"/* \
    --write recurrent/local/"$corpus".json
done
```
