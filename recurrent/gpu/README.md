# GPU measurements for two-anchor recurrence

The [raw report](../results/bit/gpu.json) keeps training identities, split
digests, forward and gradient errors and individual timing samples. These are
byte models trained in this repository. The measurements do not transfer to
the pretrained Qwen and Gemma models.

## Prediction quality

Four 512-wide, four-layer models saw the same 3,200 batches of 32 × 256
WikiText-2 targets with seed 37 on one L40S. They share a causal phrase reader
with the `phrase8_16` policy. The Transformer uses a 256-byte attention window
with a cache during stream evaluation. All models predict all 1,287,655 test
targets. Lower bits per byte (BPB) is better.

| Model | Parameters | Test BPB | Correct next bytes | Test seconds |
| --- | ---: | ---: | ---: | ---: |
| Windowed Transformer | 11,148,800 | 1.590837 | 878,525 | 2.156 |
| Single recurrent state | 11,150,848 | 1.548762 | 890,543 | 3.095 |
| Recent-step control | 11,150,848 | 1.544927 | 891,000 | 4.763 |
| Two-anchor read | 11,150,848 | 1.543292 | 891,373 | 4.207 |

The two-anchor read gained 12,848 correct bytes over attention and 373
over the recent-step control. Its training run took 133.74 s versus 37.74 s
for attention, using the original PyTorch recurrence. On the four Canterbury
texts it beat attention on BPB only on `asyoulik.txt`. This comparison uses
one seed. See the [smaller replication](../retuning.md) for between-seed variation.

## Timings with phrase lookup disabled

[scan.py](scan.py) implements a Triton forward and reverse pass. Each
128-byte block summarizes independent channels by a map `s ↦ p s + h`.
An exclusive scan gives each block its incoming state. The reverse pass
uses the same composition in reverse order for the incoming adjoints.
Reassociation changes floating point rounding. The retained checks compare
outputs, input gradients and bias gradients with PyTorch in FP32 and BF16.

The [step benchmark](steps.py) fixes the input to 8,192 targets. Each
sample is the mean of ten synchronized steps after six warmups. Medians
below include loss, backpropagation, norm clipping and AdamW. Each kernel
starts from its own initialization. These timings measure throughput only.

| Batch × length | L40S scan, ms | L40S attention, ms | RTX PRO 6000 Blackwell scan, ms | Blackwell attention, ms |
| --- | ---: | ---: | ---: | ---: |
| 32 × 256 | 8.520 | 8.899 | 5.143 | 5.387 |
| 4 × 2,048 | 8.546 | 10.076 | 5.166 | 6.248 |
| 1 × 8,192 | 8.597 | 14.161 | 5.224 | 9.075 |

[Prefill](prefill.py) uses the trained weights, a resident input and BF16
autocast on the L40S. It projects the final position of each tile. The
Transformer computes full causal attention, without the 256-byte window.
The recurrence carries state across tiles of up to 16,384 bytes. A separate
8,192-byte FP32 check against the unfused scan found zero changed greedy
predictions and relative logit error 5.21 × 10⁻⁷.

| Bytes | Scan seconds | Dense seconds | Dense / scan |
| ---: | ---: | ---: | ---: |
| 8,192 | 0.00273 | 0.00469 | 1.72 |
| 32,768 | 0.01006 | 0.03655 | 3.63 |
| 65,536 | 0.02012 | 0.12718 | 6.32 |
| 131,072 | 0.04019 | 0.45762 | 11.39 |
| 1,048,576 | 0.32092 | — | — |
| 4,000,000 | 1.22616 | — | — |

No dense reference was run above 131,072 bytes. The shorter times exclude
loading, tokenization, external memory, decoding and the cost of reading a
reply. The separate [Bit benchmark](bit_speed.py) took 1.32342 s on the
4M input at the `fresh` checkpoint, before the learned copy registers.

## Reproduce

Use a CUDA environment with PyTorch, Triton and Safetensors. The recorded
device versions are in the report. Run from the repository root. Choose a
fresh working directory. Place the four unmodified Canterbury files
`alice29.txt`, `asyoulik.txt`, `lcet10.txt` and `plrabn12.txt` in `inputs`.
Prepare the other three files with `datasets` installed, then check all
seven files against `quality.env.files`. The training budget is a wall time
limit for the script, independent of any cloud resource lifetime.

```sh
mkdir -p inputs
python -c 'from pathlib import Path
import torch
from recurrent.data import wikitext
for split,data in wikitext(torch.device("cpu"))[0].items():
    Path("inputs",split).write_bytes(data.numpy().tobytes())'
python -m recurrent.gpu.compare --inputs inputs --output wide --seconds 1800
python -m recurrent.gpu.scan --output check.json
python -m recurrent.gpu.steps --text inputs/train --output speed.json
python -m recurrent.gpu.steps --text inputs/train --output chunks.json --chunked
python -m recurrent.gpu.prefill --root wide --text inputs/train --output prefill.json
```

[Dialogue experiments and long-history controls](../dialogue/README.md)
start from `wide/wide-retuned-37.safetensors`. Keep each checkpoint beside
its matching JSON file.
