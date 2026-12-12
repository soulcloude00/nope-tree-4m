"""CPU checks. No model download, cloud runner or training dataset needed."""
import json
from pathlib import Path

import pytest
import torch
import torch.nn.functional as F

from .age import score
from .data import recall
from .extrapolation import audit, configure, continuous, segments
from .memory import POLICIES, SuffixTree, lookup, rolling
from .model import ByteLM, MODELS, scan
from .summarize import summarize, summarize_extrapolation
from .run import fit


def test_implicit_paths_equal_online_tree_at_every_prefix():
    torch.manual_seed(202)
    for x in (torch.randint(0, 4, (4, 521)), torch.zeros(3, 41, dtype=torch.long),
              torch.tensor([[1], [255]])):
        value, depth = lookup(x)
        for b, row in enumerate(x.tolist()):
            tree = SuffixTree()
            online = [tree.push(token) for token in row]
            assert online == list(zip(value[b].tolist(), depth[b].tolist()))
    with pytest.raises(ValueError):
        SuffixTree().push(256)


def test_latest_update_and_shorter_parent_fallback():
    tree = SuffixTree()
    key = [1, 2, 3, 4, 5, 6]

    def feed(tokens):
        return [tree.push(byte) for byte in tokens][-1]

    assert feed(key) == (0, 0)
    assert feed([71]+key) == (71, 3)
    assert feed([39]+key) == (39, 3)
    assert feed([83, 7, 2, 3, 4, 5, 6]) == (83, 2)
    assert feed([12]+key) == (83, 3)


@pytest.mark.parametrize("window", [1, 7, 23, 2048])
def test_rolling_reads_equal_a_fresh_trie_on_each_visible_prefix(window):
    ids = torch.randint(0, 3, (2, 111), generator=torch.Generator().manual_seed(100))
    value, depth = rolling(ids, window)
    for b, row in enumerate(ids.tolist()):
        for end in range(1, len(row)+1):
            tree = SuffixTree()
            expected = [tree.push(token) for token in row[max(0, end-window):end]][-1]
            assert expected == (value[b, end-1], depth[b, end-1])


def test_rolling_expiration_local_precedence_and_exact_signed_phrase_matches():
    key = list(range(255, 239, -1))
    # The latest eight-byte address has a different successor from the latest 16-byte one.
    tokens = key+[127]+key+[108]+key[-8:]+[111]+key[-4:]+[52]+key
    ids = torch.tensor([tokens])

    def read(window, policy, sequence=ids):
        return tuple(x[0, -1].item() for x in rolling(sequence, window, policy))

    assert read(21, "phrase8_16") == (52, 2, 108, .5)
    assert read(21, "soft6") == (52, 2, 111, .25)
    assert read(28, "phrase8_16") == (111, 3, 0, 0.)
    assert read(27, "phrase8_16") == (52, 2, 108, .5)
    changed = ids.clone()
    changed[0, -16] ^= 128
    assert read(21, "phrase8_16", changed) == (52, 2, 111, .25)
    assert read(21, "phrase16", changed) == (52, 2, 0, 0.)


def test_soft_read_interpolates_updates_with_the_existing_gate():
    reader = ByteLM("recurrent_tree", 32, 2).read
    latent = torch.randn(1, 4, 32)
    depth = torch.tensor([[0, 1, 2, 3]])
    value = torch.tensor([[0, 96, 101, 240]])
    remote = torch.tensor([[255, 17, 90, 0]])
    weight = torch.tensor([[.5, .25, .5, 0.]])
    local = reader(latent, value, depth)
    old = reader(latent, remote, torch.full_like(depth, 3))
    mixed = torch.lerp(local, old, weight[..., None])
    torch.testing.assert_close(reader(latent, value, depth, remote, weight), mixed)


@pytest.mark.parametrize("kind", ["recurrent_tree", "transformer_tree"])
@torch.inference_mode()
def test_remote_reads_causal_across_scoring_chunks(kind):
    torch.manual_seed(500)
    model = ByteLM(kind, 32, 2).eval()
    if not model.recurrent:
        for block in model.blocks:
            block.mix.window = 12
    tokens = torch.randint(0, 256, (60,)).repeat(3)
    ids = tokens[None, :-1]
    changed = ids.clone()
    changed[:, 95:] = 0
    for policy in POLICIES:
        reads = rolling(ids, 24, policy)
        for original, mutated in zip(reads, rolling(changed, 24, policy), strict=True):
            assert torch.equal(original[:, :95], mutated[:, :95])
        assert reads[3][:, 75].item() > 0
        logits = model.segment(ids, reads)[0]
        torch.testing.assert_close(logits[:, :60], model(ids[:, :60]), atol=1e-5, rtol=1e-5)
        report = score(model, tokens, policy, window=24, chunk=37)
        expected = F.cross_entropy(logits[0], tokens[1:])/torch.log(torch.tensor(2.))
        assert report["bpb"] == pytest.approx(float(expected), abs=1e-5)
        assert sum(r["reads"] for r in report["remote"].values()) == int((reads[3] > 0).sum())


@pytest.mark.parametrize("n", [1, 13, 32, 33, 97, 256])
def test_scan_values_and_gradients_match_serial_recurrence(n):
    torch.manual_seed(312)
    f = torch.rand(2, n, 7)*.5+.5
    f[:, :, :2] = torch.tensor([.5, 1.])
    f.requires_grad_()
    u = torch.randn_like(f, requires_grad=True)
    h0 = torch.randn(2, 7, requires_grad=True)
    h, states = h0, []
    for i in range(n):
        h = f[:, i]*h+(1-f[:, i])*u[:, i]
        states.append(h)
    expected = torch.stack(states, 1)
    actual = scan(f, u, h0)
    torch.testing.assert_close(actual, expected, atol=2e-6, rtol=2e-6)
    weights = torch.randn_like(expected)
    grads = [torch.autograd.grad(out, (f, u, h0), weights) for out in (actual, expected)]
    for a, b in zip(*grads):
        torch.testing.assert_close(a, b, atol=1e-5, rtol=5e-5)


@pytest.mark.parametrize("kind", MODELS)
def test_future_mutation_truncation_and_parameter_updates(kind):
    torch.manual_seed(73)
    model = ByteLM(kind, 32, 2)
    x = torch.randint(0, 3, (2, 140))
    original = model(x)
    changed = x.clone()
    changed[:, 43:] = 255
    torch.testing.assert_close(model(changed)[:, :43], original[:, :43], atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(model(x[:, :43]), original[:, :43], atol=1e-5, rtol=1e-5)
    before = model.token.weight.detach().clone()
    opt = torch.optim.AdamW(model.parameters(), lr=.001)
    F.cross_entropy(original[:, :-1].flatten(0, 1), x[:, 1:].flatten()).backward()
    for p in model.parameters():
        assert p.grad is not None and torch.isfinite(p.grad).all()
    if model.read:
        assert model.read.value.weight.grad.abs().sum() > 0
    opt.step()
    assert not torch.equal(model.token.weight, before)


@pytest.mark.parametrize("kind", ["recurrent", "recurrent_tree"])
def test_no_attention_and_equivalent_streaming(kind, monkeypatch):
    def forbidden(*args, **kwargs):
        pytest.fail("Recurrent models must not call attention")

    monkeypatch.setattr(F, "scaled_dot_product_attention", forbidden)
    torch.manual_seed(19)
    model = ByteLM(kind, 32, 2)
    x = torch.randint(0, 3, (1, 113))
    positions = torch.tensor([112, 101, 5, 42, 42])
    ref = model(x)[:, positions]
    for chunk in (1, 23, 64):
        torch.testing.assert_close(model(x, positions, chunk=chunk), ref, atol=2e-5, rtol=2e-5)
    tree, state, logits = SuffixTree(), None, []
    for i, token in enumerate(x[0].tolist()):
        read = tuple(torch.tensor([[z]]) for z in tree.push(token)) if model.read else None
        pred, state = model.segment(x[:, i:i+1], read, state)
        logits.append(pred)
    torch.testing.assert_close(torch.cat(logits, 1)[:, positions], ref, atol=2e-5, rtol=2e-5)


@pytest.mark.parametrize("mode", ["random", "near", "update", "early"])
def test_recall_names_split_operation_and_target_mask(mode):
    for heldout in (False, True):
        x, pos, y, op = recall(torch.Generator().manual_seed(89), 8, 256, mode=mode, heldout=heldout)
        assert x.size(1) == pos[-1]+1
        assert torch.equal(x[:, pos[:-1]+1], y[:, :-1])
        names = x[:, :-7].unflatten(1, (-1, 8))[:, :, 1:6]
        assert (names.sum(-1) % 2 == int(heldout)).all()
        value, depth = lookup(x)
        assert (depth[:, pos] == 3).all()
        original = value[:, pos]
        assert torch.equal(y, torch.where(op == 0, original, (13*original+7) % 32+128))
        assert ((original != y) == (op == 1)).all()


def test_parameter_budgets():
    counts = [sum(p.numel() for p in ByteLM(kind).parameters()) for kind in MODELS]
    assert max(counts) < 1.01*min(counts)


@torch.inference_mode()
def test_window_visibility_and_frequency_restore():
    torch.manual_seed(318)
    model = ByteLM("transformer_tree", width=32, layers=1)
    mix = model.blocks[0].mix
    x = torch.randn(1, 298, 32)
    refs = [mix.freq.clone()]
    expected = mix(x[:, -256:], None)[0][:, -1]
    configure(model, refs, "window")
    actual = mix(x, None)[0]
    torch.testing.assert_close(actual[:, -1], expected, atol=1e-5, rtol=1e-5)
    x[:, 200:] *= -4
    torch.testing.assert_close(mix(x, None)[0][:, :200], actual[:, :200])
    configure(model, refs, "uniform")
    assert mix.window is None
    torch.testing.assert_close(mix.freq, refs[0]/8)
    configure(model, refs, "graded")
    torch.testing.assert_close(mix.freq[0], refs[0][0])
    torch.testing.assert_close(mix.freq[-1], refs[0][-1]/8)
    configure(model, refs, "unscaled")
    torch.testing.assert_close(mix.freq, refs[0])


@pytest.mark.parametrize("kind", ["recurrent_tree", "transformer_tree"])
@torch.inference_mode()
def test_continuous_and_matched_reset_conditions(kind):
    torch.manual_seed(159)
    model = ByteLM(kind, width=32, layers=3).eval()
    if not model.recurrent:
        for layer in model.blocks:
            layer.mix.window = 12
    tokens = torch.randint(0, 4, (233,))
    x = tokens[None, :-1]
    actual = torch.cat([y for _, y in segments(model, x, lookup(x), 43, True)], 1)
    torch.testing.assert_close(actual, model(x), atol=1e-5, rtol=1e-5)
    report = continuous(model, tokens, 43)
    assert report["bytes"] == len(tokens)-1
    reset = torch.cat([model(chunk) for chunk in x.split(43, dim=1)], 1)
    for mode, logits in (("reset", reset), ("both", model(x))):
        expected = F.cross_entropy(logits[0], tokens[1:])/torch.log(torch.tensor(2.))
        assert report[mode]["bpb"] == pytest.approx(float(expected), abs=1e-5)
    assert report["trie_all"]["hits"] > report["trie_local"]["hits"]
    assert sum(row["matches"] for row in audit(tokens).values()) == report["trie_all"]["depth_six"]


def test_two_read_inputs_hide_left_operand_and_share_optimisation_data():
    gen = torch.Generator().manual_seed(281)
    for mode in ("random", "near", "update", "early"):
        x, p, y, operands = recall(gen, 4, 256, pairs=True, heldout=True, mode=mode)
        assert torch.all(x[:, p-7] == 21)
        retrieved = lookup(x)[0]
        assert torch.equal(retrieved[:, p-8] & 15, operands[:, ::2])
        assert torch.equal(retrieved[:, p] & 15, operands[:, 1::2])
        assert torch.equal(192+(operands[:, ::2] ^ operands[:, 1::2]), y)
        assert torch.equal(x[:, p[:-1]+1], y[:, :-1])
    batches = []
    for aux in (False, True):
        model = ByteLM("recurrent_tree", 32, 2)
        model.head = torch.nn.Linear(32, 288, bias=False)
        batches.append(fit(model, None, gen.manual_seed(2), 2, 2, 256, auxiliary=aux)["first_batch"])
    assert batches[0] == batches[1]


@pytest.mark.parametrize("name", ["pilot", "aws_s73"])
def test_matched_pilot_and_reject_malformed_reports(name):
    data = json.loads((Path(__file__).parent/"results"/f"{name}.json").read_text())
    result = summarize(data)
    assert result["recall/2048/recurrent_tree"]["n"] == 4096
    assert result["speed/4000000/recurrent_tree"]["n"] == 1
    data["rows"][-1]["train"]["first_batch"] = "mismatched"
    with pytest.raises(ValueError, match="Unmatched"):
        summarize(data)
    data["rows"].pop()
    with pytest.raises(ValueError, match="Missing"):
        summarize(data)


def test_text_runs_share_corpus_and_target_counts():
    folder = Path(__file__).parent/"results"
    report = json.loads((folder/"text.json").read_text())
    result = summarize(report)
    assert len(result) == 16
    assert result["training/text/recurrent_tree"]["parameters"] == 360960
    report["rows"][-1]["metrics"][-1]["bytes"] -= 1
    with pytest.raises(ValueError, match="Unmatched"):
        summarize(report)


def test_paired_synthetic_results_reject_changed_labels_and_unpaired_timings():
    data = json.loads((Path(__file__).parent/"results"/"recall.json").read_text())
    result = summarize(data)
    assert result["speed/4000000/recurrent_tree"]["n"] == 3
    assert result["recall/2048/transformer_tree"]["n"] == 12288
    probe = data["rows"][0]["speed"][0]
    label = probe["label"]
    probe["label"] = 0
    with pytest.raises(ValueError, match="Unmatched"):
        summarize(data)
    probe["label"] = label
    probe["seconds"] = []
    with pytest.raises(ValueError, match="timing"):
        summarize(data)


def test_auxiliary_targets_use_same_training_examples_and_held_out_answers():
    data = json.loads((Path(__file__).parent/"results"/"pairs.json").read_text())
    stats = summarize(data)
    assert stats["pairs/2048/recurrent_tree/auxiliary"]["questions"] == 4096
    data["rows"][0]["long"]["label"] = 0
    with pytest.raises(ValueError, match="Unmatched long probes"):
        summarize(data)


@pytest.mark.parametrize("name", ["extrapolation", "continuous"])
def test_stream_controls_repeat_native_scores_and_include_complete_test_split(name):
    folder = Path(__file__).parent/"results"
    original = json.loads((folder/"text.json").read_text())
    data = json.loads((folder/f"{name}.json").read_text())
    env, rows = data["env"], data["rows"]
    summarize_extrapolation(env, rows, set(env["seeds"]), original)
    primary = {r["seed"]: r["metrics"] for r in original["rows"] if r["model"] == env["model"]}
    for row in rows:
        assert row["native"] == primary[row["seed"]][1]
        if name == "extrapolation":
            assert row["unscaled"] == primary[row["seed"]][2]
    rows[0]["continuous"]["bytes"] -= 1
    with pytest.raises(ValueError, match="stream"):
        summarize(data)


def test_age_selection_and_repeat_of_original_persistent_results():
    folder = Path(__file__).parent/"results"
    data = json.loads((folder/"age.json").read_text())
    env = data["env"]
    assert env["policies"] == json.loads(json.dumps(POLICIES))
    assert env["window"] == env["chunk"] == 2048
    summarize(data)
    for kind, name in [("recurrent_tree", "continuous"), ("transformer_tree", "extrapolation")]:
        previous = json.loads((folder/f"{name}.json").read_text())
        assert env["corpus"] == previous["env"]["corpus"]
        rows = {r["seed"]: r for r in data["rows"] if r["model"] == kind}
        for original in previous["rows"]:
            row = rows[original["seed"]]
            assert row["train"]["first_batch"] == original["train"]["first_batch"]
            for key in ("correct", "bpb"):
                assert row["test"]["persistent"][key] == original["continuous"]["both"][key]
    selected = env["selected"]["recurrent_tree"]
    for row in data["rows"]:
        if row["model"] == "recurrent_tree":
            row["validation"][selected]["bpb"] += 1
    with pytest.raises(ValueError, match="validation selection"):
        summarize(data)
