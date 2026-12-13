# Choosing how quickly to forget after reading a sequence

Can a new byte change how much earlier evidence matters without replaying
that evidence? The [retuned recurrent block](model.py) stores two summaries
per channel. At read time it asks what one normalized recurrent state
would have been if every retention gate since the beginning had been
shifted by a common amount. The requested shift can differ at every
position. The gate values can vary arbitrarily in time.

For example, a base retention of 0.9 can become anything from 0.727 to
0.966 over the query range used here. For a constant gate the corresponding
half-lives are about 2.2 and 19.8 steps. Changing the read at step 200
does not modify the summaries stored for step 201.

The result below bounds the read error for one channel in a layer with
**fixed projected inputs and gates**. It cannot bound a model's change in
logits, language quality, memory for facts or number of correct answers.
The inputs to later layers depend on earlier reads.

## What replay would compute

Let $v_t$ be the projected value, $1/2\le f_t\le 1$ the original retention
and $s_t=\sqrt{1-f_t^2}$. For any fixed real $z$ with $|z|<1$ define

$$f_t(z)=\frac{f_t-z}{1-z f_t},\qquad
s_t(z)=\frac{s_t\sqrt{1-z^2}}{1-z f_t}.$$

This subtracts $\operatorname{atanh}(z)$ from $\operatorname{atanh}(f_t)$
and handles $f_t=1$ by continuity. The pair has unit squared norm.
With zero initial state define the reference read by

$$H_z[v]_t=f_t(z)H_z[v]_{t-1}+s_t(z)v_t.$$

For a read at time $t$, the *same* chosen $z_t$ applies to all $i\le t$.
Using $z_i$ at each earlier step would answer a different question.
Replaying each prefix separately costs quadratic total work. Our
approximation has two scalar state updates per step for any sequence length.

## A causal identity and its remainder

At any anchor $a\in(-1,1)$ form the complementary sequence

$$r_t=f_t(a)v_t-s_t(a)H_a[v]_{t-1}.$$

Each step is a rotation, so $\sum_{i\le t} r_i^2 =
\sum_{i\le t}v_i^2-H_a[v]_t^2$. With $u=(z-a)/(1-az)$ one has the
following **exact identity**, even for input-dependent gates.

$$H_z[v]_t=\sqrt{1-u^2}H_a[v]_t+u H_z[r]_t.$$

To verify it, use the proposed identity at $t-1$ and substitute the two
recurrences on the right. The coefficient of $H_z[r]_{t-1}$ is $u f_t(z)$.
The coefficient of $H_a[v]_{t-1}$ is
$\sqrt{1-u^2}f_t(a)-u s_t(z)s_t(a)=\sqrt{1-u^2}f_t(z)$.
The coefficient of $v_t$ is
$\sqrt{1-u^2}s_t(a)+u s_t(z)f_t(a)=s_t(z)$.
The initial states agree. This proof uses no assumption of stationarity.

For $K$ anchors $a_1,\dots,a_K$, pass the residual of each rotation into
the next. Write $r^{(0)}=v$, $h_k=H_{a_k}[r^{(k-1)}]_t$,
$u_k=(z-a_k)/(1-za_k)$ and $B_j=\prod_{i=1}^j u_i$, with $B_0=1$.
Repeated substitution gives

$$H_z[v]_t =
\sum_{k=1}^K B_{k-1}\sqrt{1-u_k^2}\, h_k
+ B_K H_z[r^{(K)}]_t.$$

The sum of the squared read coefficients telescopes to $1-B_K^2$.
Discarding the last term therefore has a data-dependent absolute error bound

$$|H_z[v]_t-\widehat H_z[v]_t|
\le |B_K|\sqrt{\sum_{i\le t}v_i^2-\sum_{k=1}^K h_k^2}.$$

There is no division by a small target output. The bound scales with input
energy and permits a large relative error when the requested read is small.
It holds simultaneously for all $z$, including a choice made from current
data. Repeating the anchor zero twice gives the [state and sensitivity](scaling.md#predicting-with-the-sensitivity-to-forgetting)
and the read $\sqrt{1-z^2}(h_1+z h_2)$. The original sensitivity model
uses a different output gate.

## Two independent states in parallel

Choose anchors $-a,+a$ and store $L=H_{-a}[v]_t$ and $R=H_a[v]_t$
directly. Each sees the same values, making the two scans independent.
In the identity above the second read is exact at $z=a$.
Solving for the second cascade state gives
$h_2=(R-\sqrt{1-b^2}L)/b$ with $b=2a/(1+a^2)$. Substitution eliminates
the serial cascade and gives the implemented formula

$$\widehat H_z=
\frac{(1+a^2)\sqrt{(1-z^2)(1-a^2)}}{1-a^2 z^2}
\left(\frac{L+R}{2}+\frac{z}{2a}(R-L)\right).$$

It is exact at either anchor. At any other query the residual multiplier is
$B_2=(z^2-a^2)/(1-a^2z^2)$.

### Choice of the anchors

For $|z|\le r<1$ choose
$a^2=r^2/(1+\sqrt{1-r^4})$. This minimizes the largest $|B_2|$ among
two real anchors. A direct proof uses the coordinates $x=\operatorname{atanh}z$,
$A_i=\operatorname{atanh}a_i$ and $D=\operatorname{atanh}r$. Each
factor has magnitude $|\tanh(x-A_i)|$. Moving an exterior anchor to the
nearest endpoint cannot increase the error. For two interior anchors at
$c-d,c+d$, their midpoint gives the lower bound $\tanh^2 d$.
The farther endpoint gives at least $\tanh(D-d)\tanh(D+d)$.
Centering the pair at zero attains both bounds and the larger one is
the maximum, since the symmetric product is monotone in $z^2$ before
taking the absolute value. The first bound increases with $d$ while
the second decreases. Equating them gives
$a^2=(r^2-a^2)/(1-a^2r^2)$, whose smaller root is the value above.

For $r=1/2$, two zero anchors give a worst multiplier of $0.25$.
The two separated anchors, $a\approx0.356394$, lower it to
$0.127017$. This is an improvement in the **worst error bound**.
The two zero anchors are exact at $z=0$, where the separated pair
has its largest bound. The approximation can be worse on specific reads.

### Why the worst-case multiplier is sharp

A row vector $k_z$ maps the input through position $t$ to $H_z[v]_t$.
Put $P_z=\prod_{i\le t} f_i(z)$ and
$G(x,y)=\sqrt{(1-x^2)(1-y^2)}/(1-xy)$. At every step
$s_i(x)s_i(y)=G(x,y)(1-f_i(x)f_i(y))$. The inner product telescopes to

$$\langle k_x,k_y\rangle=G(x,y)(1-P_x P_y).$$

For a constant original gate strictly below one, $P_x$ tends to zero at
every fixed interior anchor and query. For two distinct anchors consider
the part of $k_z$ orthogonal to their span. Its squared norm is the
determinant of the three-row Gram matrix divided by that of the two-row
matrix. In the limit, factoring the row and column normalizations and
using the Cauchy determinant gives
$\det G(x_i,x_j)=\prod_{i<j}((x_i-x_j)/(1-x_ix_j))^2$.
The ratio is $B_2^2$. Opposite unit inputs along this orthogonal part
have the same two stored scalars and opposite desired reads. A decoder
given just those scalars, the fixed gates and query must err by at least
the orthogonal norm on one of them. This establishes sharpness in the
supremum over sequence lengths and unit-energy inputs. The claim is
restricted to these two independent anchor summaries. There is no
optimality claim among all possible recurrent architectures.

### Holding the newest input apart

The current projected value is still available when we compute the read.
[The last-step variant](model.py) projects only the previous bank and
applies the requested final transition exactly. With the same two stored
states and $Q_z$ denoting the two-anchor projection, use

$$\widetilde H_{z,t}=f_t(z) Q_z(L_{t-1},R_{t-1})+s_t(z)v_t.$$

The error is $f_t(z) B_2(z) H_z[r^{(2)}]_{t-1}$. In particular the
operator norm of the error for a fixed last gate $f$ and $|z|\le 1/2$
is at most $a^2(f+1/2)/(1+f/2)$. The maximum follows because
$f_t(z)$ is nonnegative and nonincreasing here and the left endpoint
also maximizes $|B_2|$. For any given final $f$, take the long-prefix
witness from the preceding sharpness argument at $z=-1/2$ and append
$v_t=0$. The decoder sees the same earlier summaries and the same newest
input for opposite witnesses. This attains the bound in the limit.
Allowing the last gate to equal one leaves the unconditional worst case
unchanged.

We recorded all channels at all three layers of the frozen seed-37
two-anchor model on 256 disjoint WikiText-2 validation windows. For each
query we reconstructed the full FP64 impulse response with the actual
gates. Each row below pools 73,728 comparisons. RMS errors compare each
read with full retrospective replay using identical inputs.

| Bytes in prefix | Both anchors through last step | Newest step exact | Lower absolute error |
|---:|---:|---:|---:|
| 1 | 0.02527 | 0.00000 | 100.0% |
| 8 | 0.07332 | 0.05351 | 62.0% |
| 32 | 0.10421 | 0.07988 | 63.6% |
| 128 | 0.11636 | 0.09285 | 63.8% |
| 256 | 0.11827 | 0.09478 | 64.2% |

At byte 256 the RMS error decreased by **19.86%**. Absolute error rose
in 35.8% of channels. The largest gap between FP32 execution and its
explicit FP64 projected row was below $1.82\times 10^{-5}$.
The [archive](results/projection.json) records all window positions
and the sums of squares. This experiment isolates a scalar read within
a frozen model. Training with the more accurate read can still yield
higher language loss.

```sh
python -m recurrent.projection --checkpoint recurrent/local/retuned.safetensors \
  --write recurrent/local/projection.json
python -m recurrent.summarize recurrent/local/projection.json
```

## More than two summaries

The two-node construction can be iterated without solving for elliptic
functions. Start with $r_1=r$ and $B_1(z)=z$. For $K=1,2,4,\dots$ set

$$r_{2K}=\frac{r_K^2}{1+\sqrt{1-r_K^4}},\qquad
B_{2K}(z)=\frac{B_K(z)^2-r_{2K}}{1-r_{2K} B_K(z)^2}.$$

Every fold takes the preceding interval onto $[-r_{2K},r_{2K}]$,
separately on each side of zero. Each monotone traversal becomes two.
The final $K$ real roots are distinct. To find them work backwards
from zero, replacing each target $w$ by the two values
$\pm\sqrt{(w+r_{2j})/(1+r_{2j}w)}$ at the fold from $j$ to $2j$.
The rational product with these roots equals $B_K$. One way to see
this is to factor each numerator and use its reversed polynomial for
the denominator, with the sign fixed by $B_K(1)=1$.

The $K+1$ alternating extrema prove optimality among products of $K$
real factors. Suppose a competitor $\tilde B$ had strictly smaller
uniform magnitude. Their difference would change sign at least $K$
times on $[-r,r]$. Write $B_K=P/Q$ and $\tilde B=\tilde P/\tilde Q$
with $Q(z)=z^KP(1/z)$ and likewise for $\tilde Q$. Clearing denominators
gives a numerator $N=P\tilde Q-\tilde P Q$ with
$z^{2K}N(1/z)=-N(z)$. At least $K-1$ of the interior roots are nonzero,
so there are also at least $K-1$ distinct roots outside the unit interval.
The two roots at $-1$ and $1$ would give at least $2K+1$ distinct roots,
impossible for a nonzero polynomial of degree at most $2K$.

| Stored scalars per channel | Repeated zero anchor bound, $r=1/2$ | Separated anchor bound |
| ---: | ---: | ---: |
| 1 | 0.5 | 0.5 |
| 2 | 0.25 | 0.127017 |
| 4 | 0.0625 | 0.00806714 |
| 8 | 0.00390625 | 0.0000325394 |

These are exact-arithmetic upper bounds as fractions of input norm,
rounded for display. One query is compared against replay. The language
model still forgets, even with exact replay.

### Linear work in the number of anchors

The [evaluation implementation](retuning.py) stores the $K$ independent
reads $H_{a_i}[v]_t$. It reconstructs the truncated cascade using

$$\widehat H_z = \sum_i H_{a_i}[v]_t
  \frac{\sqrt{(1-z^2)(1-a_i^2)}}{1-a_i z}
  \prod_{j\ne i}\frac{u_j(z)}{u_j(a_i)}.$$

Both this expression and the truncated cascade agree with the exact
read at all $K$ anchors. Multiplying each by
$\prod_i(1-a_i z)/\sqrt{1-z^2}$ gives a polynomial in $z$ of degree at
most $K-1$, so they agree everywhere. The denominators $u_j(a_i)$ for
$j\ne i$ are nonzero and fixed. For each query one forward pass keeps
prefix products. Nested multiplication supplies suffix products.
This takes $O(K)$ operations per channel and position after $O(K^2)$
scalar setup and also works at a node without a division by $z-a_i$.

[Checks](test_retuning.py) compare the products with repeated folds,
verify exact interpolation at every node, build the complete input
coefficient vectors for varying retentions, and check the norm of
the entire error vector. The tests also cover independent chunking and
finite gradients. The implementation supports one, two, four or eight
nodes. The mathematics alone does not ensure numerical stability at
higher orders.

## Implementation and checks

The readout uses $z_t=\tfrac12\tanh(g_t)$, followed by
$\operatorname{SiLU}(g_t)\widehat H_{z_t}$ and the original output
projection. The query shares the existing gate. It adds no learned
parameters. The two state vectors store 2,304 bytes for three FP32
layers of width 96. The separate suffix index, network weights and
temporary activations are excluded.

In training the shortest anchored retention can be about 0.175. A
32-step product is representable in FP32 but its squared reciprocal
can overflow during differentiation. We reproduced this failure and
reduced the group size to 16 for this block. The lower bound of $0.17$
on each factor keeps every reciprocal square below $2^{82}$. Long
sequences use the same binary scan over group summaries.

[Tests](test_boundary.py) check the exact remainder against serial
replay, the error bound for queries that change on every step, the
identity at the two anchors, independent double-precision gradients,
saturated gates, causality and chunked evaluation.
[Native CPU](test_inference.py) and [browser](test_generate.py) checks
compare separate implementations to the tensor model.

## What changes on held-out text?

All recurrent variants below have 360,960 learned parameters. They use
the same seed-37 recipe, 3,200 updates of 32 windows of 256 bytes and
the same first input batch. A 360,672-parameter Transformer uses a
256-byte causal window. Every model gets the same indexed phrase reader.
We score continuous WikiText-2 streams, resetting state at the start of
each split. The raw scores include the hidden-state phrase update.
The last column adds the [online output mixture](scaling.md#combining-the-two-ways-to-weigh-a-match)
to those same logits. Lower bits per byte is better.

| Model | Raw validation | Raw test | Raw correct out of 1,287,655 | Test with mixture |
|---|---:|---:|---:|---:|
| Cached Transformer | 1.80779 | 1.81090 | 826,588 | 1.68848 |
| Ordinary recurrence | 1.75183 | 1.75673 | 841,151 | 1.64589 |
| Normalized input gain | 1.75157 | 1.75202 | 842,888 | 1.64355 |
| Rotation with immediate residual | 1.75941 | 1.76330 | 839,402 | 1.64911 |
| State and sensitivity | 1.75260 | 1.75852 | 840,931 | 1.64712 |
| Two anchors with a new query per byte | **1.73551** | **1.74170** | **843,981** | **1.63484** |

In this [matched set](results/cells.json) retuning saved 0.01503 bits
per byte and added 2,830 correct predictions relative to ordinary
recurrence. With the output mixture it added 2,401 correct predictions.
The extra state and [measured latency](scaling.md#optional-cpu-evaluator)
are real costs. Several other changes failed to improve both metrics.

### What does the trained network depend on?

Keep all weights fixed. Replace only the recurrent calculation in each
layer and feed the same byte inputs and phrase reads. A zero query fixes
the middle retention. The reverse control negates every query. The
one-node control uses the zero anchor and the corresponding interpolation
coefficient. The tangent uses the state and its first derivative at zero.
The four- and eight-anchor controls refine the approximation to the
same retrospective query. None of these controls was retrained here.

| Read at inference | State bytes | Validation | Test | Changed top choices on test |
|---|---:|---:|---:|---:|
| Trained two anchors | 2,304 | 1.73551 | 1.74170 | 0 |
| Force the query to zero | 2,304 | 2.90599 | 2.90400 | 525,948 |
| Reverse the query | 2,304 | 4.57375 | 4.56760 | 865,609 |
| One anchor | 1,152 | 2.68063 | 2.67506 | 467,085 |
| Value and tangent | 2,304 | 1.78410 | 1.79060 | 99,488 |
| Four anchors | 4,608 | 1.75743 | 1.76160 | 84,265 |
| Eight anchors | 9,216 | 1.75833 | 1.76248 | 85,043 |

The [frozen-network experiment](results/retuning.json) shows that the
trained network uses the query and depends on the particular approximation
it learned. Better scalar approximation bounds did **not** yield better
network losses after changing the inference rule. The results leave open
how these alternatives perform if trained from scratch.

After training the [CPU checkpoints](scaling.md#reproduction), reproduce
the comparisons with the same single-threaded FP32 evaluator.

```sh
python -m recurrent.scale recurrent/local/wiki37.safetensors recurrent/local/control37.safetensors \
  recurrent/local/normalized.safetensors recurrent/local/lattice.safetensors \
  recurrent/local/sensitivity.safetensors recurrent/local/retuned.safetensors \
  --continuations --library recurrent/local/memory.so --write recurrent/local/cells.json
python -m recurrent.retuning recurrent/local/retuned.safetensors \
  --library recurrent/local/memory.so --write recurrent/local/retuning.json
```

## Does the effect repeat across training seeds?

We [trained all three small networks](results/replication.json) with
initializations 37, 101 and 149. Within a seed all three see the same
training draws from a separate generator seeded 1,000 higher. We use the
last optimizer step. The table averages bits per byte over the three
seeds. Each text starts with empty state. The right column counts training
seeds where the two-anchor network reduced loss versus ordinary recurrence.

| Stream | Ordinary | Normalized gain | Two anchors | Improved seeds |
|---|---:|---:|---:|---:|
| WikiText-2 validation | 1.75376 | 1.75192 | 1.73934 | 3/3 |
| WikiText-2 test | 1.75766 | 1.75417 | 1.74509 | 3/3 |
| Same test, phrase lookup disabled | 1.98452 | 1.98156 | 1.96968 | 3/3 |
| Canterbury alice29.txt | 4.30184 | 4.32515 | 4.35036 | 1/3 |
| Canterbury asyoulik.txt | 4.61671 | 4.54400 | 4.47565 | 3/3 |
| Canterbury lcet10.txt | 3.56047 | 3.54977 | 3.57695 | 2/3 |
| Canterbury plrabn12.txt | 4.31579 | 4.22283 | 4.07413 | 3/3 |

The held-out loss reduction is **0.72%** with the same phrase reader
and **0.75%** with it disabled at inference. Both models were trained
with the reader. Top-choice accuracy rose from 65.2965% to 65.4730%.
Across the three repeats of the same 1,287,655 test targets, retuning
corrected 153,799 previously wrong choices and broke 146,978 correct
ones. The net gain was 2,830, 2,562 and 1,429 predictions for the three
seeds, respectively. There is no per-example guarantee.

Of the four plain-text files in the [Canterbury comparison](results/canterbury.json),
two improved and two deteriorated on average. Three seeds on the same
text cannot establish general language understanding. Separate
[field-name results](README.md#does-a-larger-encoder-understand-more-alternate-names)
also caution against reading better prediction as better comprehension.

The [replication script](replication.py) scores all positions including
the initial portion of each file. There is no online probability mixture.
Use the CPU library and Canterbury files in [setup](scaling.md#reproduction)
and the three seed-37 checkpoints above, then run the two additional seeds.

```sh
for seed in 101 149
do
  for method in silu normalized retuned
  do
    python -m recurrent.generate --train --threads 1 --recover --train-seed "$seed" \
      --readout "$method" --checkpoint "recurrent/local/${method}${seed}.safetensors" --bytes 1
  done
done
python -m recurrent.replication --library recurrent/local/native.so --write recurrent/local/replication.json
```

## Relation to earlier work

[Orthogonal Laguerre networks](https://research.ibm.com/publications/orthogonal-laguerre-recurrent-neural-networks)
use orthogonal filters in recurrent models. [HiPPO](https://arxiv.org/abs/2008.07669)
studies online projection of signal history. [Amin et al.](https://arxiv.org/abs/2605.06946)
learn token-dependent decay for levels in a Fenwick tree. Our query acts
on two alternative summaries of the same time steps. The products above belong
to classical rational approximation. [Ng and Tsang](https://doi.org/10.1016/j.cam.2014.08.028)
study minimizing finite Blaschke products on symmetric real intervals
in general degree. The two-anchor minimax problem has that precedent.

The research question here is how to use these identities for a
retrospective choice of the retention of **every past input-dependent
gate** in a byte network, with two parallel scans and no added projections.
A result about these scalar summaries cannot establish priority or a
performance advantage for the trained architecture.
