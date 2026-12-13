"""Streaming generation must agree with the causal, batched text evaluator."""
import json

import pytest
import torch

from .generate import generate, load, train
from .stream import OnlineReads, PackedReads, Stream
from .memory import rolling
from .model import ByteLM


@pytest.mark.parametrize("window", [1, 7, 19, 2048])
def test_online_reads_equal_stable_sort_on_overlaps_and_remote_hits(window):
    high = bytes(range(255, 239, -1))
    sequence = high + b"\0"*17 + high[-8:] + b"\x81" + high + b"y"*80 + high
    sequence += bytes(torch.randint(0, 4, (513,), generator=torch.Generator().manual_seed(9)).tolist())
    batched = rolling(torch.tensor([list(sequence)]), window, "phrase8_16")
    memory = OnlineReads(window)
    observed = [memory.push(b) for b in sequence]
    assert observed == list(zip(*(x[0].tolist() for x in batched)))
    assert len(memory.tail) == 16
    with pytest.raises(ValueError):
        memory.push(-1)


def test_bounded_memory_evicts_the_oldest_write_and_keeps_local_reads():
    first = b"qwertyuiop123456"
    sequence = first + b"X" + bytes(range(128)) + first
    small, full = OnlineReads(32, 64), OnlineReads(32)
    for b in sequence:
        x, y = small.push(b), full.push(b)
        assert x[:2] == y[:2]
        assert all(len(table) <= (32 if width <= 6 else 64) for width, table in small.tables.items())
    assert y[2:] == (ord("X"), .5) and x[2:] == (0, 0.)
    with pytest.raises(ValueError):
        OnlineReads(32, 0)


@pytest.mark.parametrize("chunk", [1, 7, 32, 83])
@torch.inference_mode()
def test_logits_across_segment_boundaries_and_independent_streams(chunk):
    torch.manual_seed(104)
    model = ByteLM("recurrent_tree", 32, 2).eval()
    text = (b"One sixteen-byte phrase." + bytes(range(61)))*2
    ids = torch.tensor([list(text)])
    expected, states = model.segment(ids, rolling(ids, 32, "phrase8_16"))
    a, b = Stream(model, window=32), Stream(model, window=32)
    blocks = [a.feed(text[i:i+chunk], last=False) for i in range(0, len(text), chunk)]
    torch.testing.assert_close(torch.cat(blocks), expected[0], atol=2e-6, rtol=1e-5)
    torch.testing.assert_close(a.states, states)
    assert b.memory.end == 0 and b.states is None
    torch.testing.assert_close(b.feed(text), expected[0, -1])
    assert all(t.shape == (1, 32) for t in b.states)
    with pytest.raises(ValueError):
        a.feed(b"")
    with pytest.raises(ValueError):
        Stream(ByteLM("transformer_tree", 32, 1))


@torch.inference_mode()
def test_sampled_prefixes_use_only_bytes_actually_generated():
    torch.manual_seed(71)
    model = ByteLM("recurrent_tree", 32, 2).eval()
    prompt = b"Here is a short prompt. Here is a short "
    actual = generate(model, prompt, 17, seed=42, temperature=.77)
    assert generate(model, prompt, 17, seed=42, temperature=.77) == actual
    rng = torch.Generator().manual_seed(42)
    observed = bytearray(prompt)
    for _ in actual:
        ids = torch.tensor([list(observed)])
        logits, _ = model.segment(ids, rolling(ids, policy="phrase8_16"))
        scores = logits[0, -1]
        p = ((scores-scores.max())/.77).softmax(-1)
        observed.append(int(torch.multinomial(p, 1, generator=rng)))
    assert bytes(observed[len(prompt):]) == actual
    for bad in (-1., float("inf"), float("nan")):
        with pytest.raises(ValueError):
            generate(model, prompt, temperature=bad)
    with pytest.raises(ValueError):
        generate(model, b"")
    with pytest.raises(ValueError):
        generate(model, prompt, count=0)


def test_checkpoint_training_reload_and_digest_protection(tmp_path, monkeypatch):
    from . import data

    def fake(device):
        return {"train": torch.arange(1024, device=device).to(torch.uint8)}, {}

    monkeypatch.setattr(data, "wikitext", fake)
    path = tmp_path / "tiny.safetensors"
    train(path, steps=1)
    model = load(path)
    assert sum(p.numel() for p in model.parameters()) == 360960
    prompt = b"a"*2049
    assert generate(model, prompt, 2, temperature=0) == generate(load(path), prompt, 2, temperature=0)
    report = json.loads(path.with_suffix(".json").read_text())
    assert report["fit"]["trace"][-1]["step"] == 1
    with pytest.raises(ValueError, match="unused"):
        train(path, steps=1)
    path.write_bytes(b"changed")
    with pytest.raises(ValueError, match="does not match"):
        load(path)


@pytest.fixture(scope="module")
def library():
    import os

    path = os.environ.get("RECURRENT_READER")
    if not path:
        pytest.skip("To test the optional CPU reader, set RECURRENT_READER to the local build")
    return path


@pytest.mark.parametrize("window,horizon", [(1, 16), (7, 17), (13, 31), (64, 65), (128, 4096)])
def test_packed_chain_wraps_and_verifies_hash_collisions(library, window, horizon):
    data = bytes(range(256)) + b"aaaaaa"*30 + b"abcde"*160
    data += bytes(torch.randint(0, 3, (1127,), generator=torch.Generator().manual_seed(41)).tolist())
    data += bytes(range(255, 233, -1))*8
    ref = OnlineReads(window, horizon)
    packed = PackedReads(library, window, horizon)
    initial = packed.storage
    start = 0
    for size in (1, 2, 1, 31, 16, 6, 97, 2048, len(data)):
        part = data[start:start+size]
        if not part:
            break
        got = packed.read(part)
        torch.testing.assert_close(got, ref.read(part), atol=0, rtol=0)
        start += len(part)
        assert packed.end == ref.end == start
        if start <= 128:
            x = torch.tensor([list(data[max(0,start-horizon):start])])
            visible = rolling(x, window, "phrase8_16")
            torch.testing.assert_close([r[:, -1] for r in got], [r[:, -1] for r in visible])
    assert start == len(data) and packed.storage == initial
    with pytest.raises(ValueError):
        packed.read(b"")
    for pair in ((1, 15), (0, 128), (64, 32), (1, 2**32+100)):
        with pytest.raises(ValueError):
            PackedReads(library, *pair)


def test_packed_full_history_and_generation_match_the_reference(library):
    data = b"before the first \0 phrase " + b"xyz"*1000 + b"before the first \0 phrase "
    reader = PackedReads(library)
    assert reader.storage >= 4000000
    reads = reader.read(data)
    torch.testing.assert_close(reads, rolling(torch.tensor([list(data)]), policy="phrase8_16"))
    assert reads[3][0, -1] == .5
    model = ByteLM("recurrent_tree", 32, 2).eval()
    for value in (0, .72):
        assert (generate(model, data, 8, temperature=value)
                == generate(model, data, 8, temperature=value, library=library))


@pytest.mark.parametrize("packed", [False, True])
def test_branches_keep_the_prefix_immutable_and_match_a_fresh_pass(packed, request):
    lib = request.getfixturevalue("library") if packed else None
    model = ByteLM("recurrent_tree", 32, 2).eval()
    prefix = Stream(model, window=24, horizon=256, library=lib)
    source = b"at the end of the line Z" + b"#"*203
    prefix.feed(source)
    for suffix in (b"at the end of the line ", b"new"*60, b"at the end of the line "):
        fork = prefix.fork()
        actual = fork.feed(suffix, mix=True)
        reference = Stream(model, window=24, horizon=256).feed(source+suffix, mix=True)
        torch.testing.assert_close(actual, reference, rtol=1e-5, atol=2e-6)
        assert prefix.memory.end == len(source)


@torch.inference_mode()
def test_output_interpolation_matches_the_score_formula():
    from .stream import COPY_MASS, mix_successor
    from .stream_eval import calibration

    torch.manual_seed(9173)
    scores = torch.randn(513, 256)
    weights = torch.tensor([0., .25, .5]*171)
    candidates = torch.randint(0, 256, (513,))
    targets = torch.randint(0, 256, (513,))
    targets[::2] = candidates[::2]
    mixed = mix_successor(scores, candidates, weights)
    lp = scores.log_softmax(-1)
    best = lp.argmax(-1)
    idx = torch.arange(len(scores))
    logprob = lp[idx, targets]
    rows = torch.stack((weights, candidates==targets, best==targets, logprob, lp.max(-1).values,
                        lp[idx, candidates], candidates<best), 1)
    results = calibration(rows.double(), {w:[a] for w,a in COPY_MASS.items()})
    assert torch.equal(mixed[weights==0], scores[weights==0])
    for width, alpha in COPY_MASS.items():
        mask = weights == width/32
        expected = (1-alpha)*scores.softmax(-1)
        expected[idx, candidates] += alpha
        torch.testing.assert_close(mixed.softmax(-1)[mask], expected[mask])
        trial = results[width]["scores"][0]
        assert trial["delta_correct"] == int(((mixed.argmax(-1)==targets)[mask]).sum() -
                                              (best==targets)[mask].sum())
        difference = (logprob - mixed.log_softmax(-1)[idx,targets])[mask].double().sum()
        assert trial["delta_bits"] == pytest.approx(float(difference)/0.69314718, abs=.0002)


def test_browser_export_embeds_weights_and_no_remote_scripts(tmp_path):
    from hashlib import sha256
    import base64
    from safetensors.torch import save_file
    from .export import export

    model = ByteLM("recurrent_tree")
    checkpoint = tmp_path/"test.safetensors"
    save_file(model.state_dict(), str(checkpoint))
    raw = checkpoint.read_bytes()
    meta = dict(model="recurrent_tree", sha256=sha256(raw).hexdigest())
    checkpoint.with_suffix(".json").write_text(json.dumps(meta))
    output = export(checkpoint, tmp_path/"demo.html")
    page = output.read_text()
    assert page.count(base64.b64encode(raw).decode()) == 1
    assert "default-src 'none'" in page and "<script src=" not in page
    assert "__ENGINE__" not in page and "__DIGEST__" not in page
    with pytest.raises(ValueError):
        export(checkpoint, checkpoint)


def test_saved_stream_results_match_validation_and_latest_records():
    from pathlib import Path
    from hashlib import sha256
    from .stream import COPY_MASS
    from .stream_eval import records
    from .summarize import summarize

    folder = Path(__file__).parent / "results"
    report = json.loads((folder/"stream.json").read_text())
    assert report["env"]["train"]["corpus"] == json.loads((folder/"age.json").read_text())["env"]["corpus"]
    assert {int(k):v for k,v in report["env"]["selected"].items()} == COPY_MASS
    result = summarize(report)
    assert result["stream/literal/mixed"] == dict(n=72, correct=46, updated_correct=17)
    for panel in report["probes"]:
        data, cases = records(panel["seed"])
        assert sha256(data).hexdigest() == panel["sha256"]
        assert len(data) == 4000000 and panel["storage"] == 44030736
        assert len({value for _, offsets, _, _ in cases for _, value in offsets}) == 32
        for station, offsets, exact, paraphrase in cases:
            for pos, value in offsets:
                assert data[pos:pos+len(exact)+4] == exact + str(value).encode()
            assert data.rfind(exact[-16:]) == offsets[-1][0]+len(exact)-16
            assert data.rfind(paraphrase[-16:]) == -1
            for r in panel["rows"]:
                if r["station"] == station:
                    assert [tuple(pair) for pair in r["records"]] == offsets
                    assert len(bytes.fromhex(r["model"])) == len(bytes.fromhex(r["mixed"])) == 4
                    assert r["suffix_copy"] == (r["expected"] if r["task"] == "literal" else None)
    report["env"]["selected"]["16"] = 0.
    with pytest.raises(ValueError, match="validation"):
        summarize(report)


def test_browser_scores_and_number_roles_match_pytorch(tmp_path):
    """Run the packaged worker logic on throwaway weights, without a browser."""
    import base64
    import os
    import shutil
    import subprocess
    from pathlib import Path
    from safetensors.torch import save_file
    from .roles import Reader, save_reader, FIELDS
    from .export import word_schema
    from .posterior import CopyPosterior
    from .transfer import Transfer
    from copy import deepcopy

    node = shutil.which("node")
    if node is None:
        pytest.skip("Node is optional for worker parity checks")
    torch.manual_seed(394)
    model = ByteLM("recurrent_tree", 64, 4).eval()
    base = tmp_path / "byte.safetensors"
    save_file(model.state_dict(), str(base))
    reader = Reader(ByteLM("recurrent_tree"))
    reader.model.read = None
    reader.weights = torch.randn(480, 4, dtype=torch.double)
    role_file = tmp_path / "role.safetensors"
    save_reader(reader, role_file)
    prompts = [b"\0\xff\x87", b"Here is a place. Here is a place",
               b"A matching phrase 3" + b"xyz"*720 + b"A matching phrase "]
    lines = [b"Station 8792 now has the dispatch code 0852.",
             b"The access code 8123 belongs to station 4192.", b"Which code is for station 0023?"]
    worker = Path(__file__).with_name("browser.js")
    js = """
const fs = require('fs');
const read = n => fs.readFileSync(process.argv[n],'base64');
const names = JSON.parse(fs.readFileSync(0,'utf8'));
const program = fs.readFileSync(process.argv[1],'utf8') +
  '\\nreturn {ByteModel,unpack,classify,transferField};';
const {ByteModel,unpack,classify,transferField} = new Function('self',program)({});
const weights = unpack(read(2)), reader = unpack(read(3));
const scores = [];
for (const x of names.prompts) {
  for (const mode of ["memory","none","adapt"]) {
    const net = new ByteModel(weights, mode !== "none",mode==="adapt" && names.calibration);
    let last;
    for (const b of Buffer.from(x,'base64')) last = net.feed(b);
    scores.push(Array.from(last));
  }
  if (names.native) {
    const net = new ByteModel(weights,true,{...names.calibration,multiple:true});
    let last;
    for (const b of Buffer.from(x,'base64')) last = net.feed(b);
    scores.push(Array.from(last));
  }
}
if (names.native) for (const [history,cue] of names.cursor) {
  const net = new ByteModel(weights,true,{...names.calibration,multiple:true,cursor:true});
  for (const b of Buffer.from(history)) net.feed(b);
  net.continuations.startPrompt();
  for (const b of Buffer.from(cue)) scores.push(Array.from(net.feed(b)));
}
for (const readout of names.variants) {
  const net = new ByteModel({...weights,readout},true);
  let last;
  for (const b of Buffer.from(names.prompts[1],'base64')) last = net.feed(b);
  scores.push(Array.from(last));
}
const labels = names.lines.map((line,i)=>classify(reader,line,i===2));
const slot = names.queries.map(q=>transferField(weights,names.schema,q)?.field ?? null);
process.stdout.write(JSON.stringify({scores,labels,slot}));
"""
    queries = ["What is the registration code for station 63?", "Which dispatch code belongs to 91?",
               "station 77 needs permission", "find the shipment code for 28", "use admission for 348"]
    native = os.environ.get("RECURRENT_CONTINUATION")
    variants = ("boundary","signed","normalized","lattice","sensitivity","retuned")
    shared = " with the same ending"*5
    cursor = [("Device Ada is 234. Device Ada is 272. ","Device Ada is 27"),
              ("Alder"+shared+"X Reed"+shared+"Y","Alder"+shared+"X!"),
              ("alpha and beta"*7,"alpha or beta?")]
    payload = json.dumps(dict(schema=word_schema(model),queries=queries,native=bool(native),variants=variants,
                              cursor=cursor,
                              calibration=dict(tilts=CopyPosterior.TILTS,masses=CopyPosterior.MASSES),
                              prompts=[base64.b64encode(t).decode() for t in prompts],
                              lines=[line.decode() for line in lines]))
    result = json.loads(subprocess.check_output([node, "-e", js, worker, base, role_file],
                                                 input=payload, text=True))
    targets = []
    with torch.inference_mode():
        for text in prompts:
            targets.append(Stream(model).feed(text))
            targets.append(model(torch.tensor([list(text)]), use_memory=False)[0, -1])
            targets.append(Stream(model,adapt=True).feed(text))
            if native:
                targets.append(Stream(model,library=native,continuation="mixture").feed(text))
        if native:
            for history,cue in cursor:
                follow = Stream(model,library=native,continuation="cursor")
                follow.feed(history.encode())
                follow.continuation.start_prompt()
                targets.extend(follow.feed(cue.encode(),last=False))
        for variant in variants:
            alt = deepcopy(model)
            for block in alt.blocks:
                block.mix.readout = variant
            targets.append(Stream(alt).feed(prompts[1]))
    transfer = Transfer(None,Reader(deepcopy(model)).model)
    for query, field in zip(queries,result["slot"],strict=True):
        resolved = transfer.resolve(query.encode())
        assert field == (None if resolved is None else FIELDS[resolved].title())
    torch.testing.assert_close(torch.tensor(result["scores"]), torch.stack(targets), rtol=1e-5, atol=5e-5)
    for i, ((slot, direction), guess) in enumerate(zip(reader(lines), result["labels"], strict=True)):
        assert guess["field"] == ("Registry", "Dispatch", "Access")[slot]
        numbers = (("8792", "0852"), ("8123", "4192"), ("0023",))[i]
        assert guess["id"] == numbers[direction if i < 2 else 0]
