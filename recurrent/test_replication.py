"""Controls use identical projections. Their reads differ even without external memory."""
import pytest
import torch

from .model import ByteLM, RADIUS
from .replication import CONTROLS, control, instant_scan, measure


def test_changing_only_the_incoming_retention_matches_a_serial_update_at_zero_and_one():
    torch.manual_seed(233)
    f = .5+.5*torch.rand(2,97,8)
    z = RADIUS*torch.tanh(torch.randn_like(f))
    f[:,::7],z[:,::7] = .5,.5
    f[:,2::7],z[:,2::7] = 1.,-.5
    f.requires_grad_()
    v = torch.randn_like(f,requires_grad=True)
    initial = torch.randn_like(f[:,0])
    y,last = instant_scan(f,v,z,initial)
    with torch.no_grad():
        h = initial.double()
        for t in range(v.size(1)):
            a,b = f[:,t].double(),z[:,t].double()
            p = (a-b)/(1-a*b)
            h = p*h+(1-p.square()).sqrt()*v[:,t].double()
            torch.testing.assert_close(y[:,t],h.float(),atol=3e-6,rtol=3e-6)
        torch.testing.assert_close(last,h.float(),atol=3e-6,rtol=3e-6)
    y.square().mean().backward()
    assert f.grad.isfinite().all() and v.grad.isfinite().all()


@pytest.mark.parametrize("method",CONTROLS)
def test_controls_have_no_extra_trainable_coefficients_and_train_through_all_layers(method):
    torch.manual_seed(37)
    reference = ByteLM("recurrent_tree",readout="retuned")
    torch.manual_seed(37)
    model = control(method)
    for p,q in zip(reference.parameters(),model.parameters(),strict=True):
        assert torch.equal(p,q)
    data = torch.randint(256,(2,128))
    data[:,64:] = data[:,:64]
    logits = model(data)
    logits.square().mean().backward()
    assert all(p.grad is not None and p.grad.isfinite().all() for p in model.parameters())
    pieces = model(data,chunk=19)
    torch.testing.assert_close(logits,pieces,atol=2e-5,rtol=2e-5)
    data[:,51:] = 13
    torch.testing.assert_close(logits[:,:51],model(data)[:,:51],atol=2e-6,rtol=2e-6)


def test_score_audit_counts_every_independent_change():
    torch.manual_seed(37)
    models = dict(silu=ByteLM("recurrent_tree"),mean=control("mean"))
    data = bytes(torch.randint(256,(2304,)).tolist())
    result = measure(models,data,None,tree=False)
    first,second = result["scores"].values()
    assert result["targets"]==len(data)-1
    assert first["correct"]+second["gained"]-second["lost"]==second["correct"]
    assert second["state_bytes"]==2*first["state_bytes"]==2304
    original,other = [m(torch.tensor([list(data[:-1])]),use_memory=False)[0].argmax(1)
                      for m in models.values()]
    labels = torch.tensor(list(data[1:]))
    assert second["changed"]==int((original!=other).sum())
    assert second["gained"]==int(((original!=labels)&(other==labels)).sum())
    assert second["lost"]==int(((original==labels)&(other!=labels)).sum())


def test_replication_checks_matched_seeds_data_budgets_and_original_outputs():
    from .test_scaling import archive
    from .summarize import summarize
    from .replication import EXTERNAL
    run = archive("replication")
    report = summarize(run)
    env = run["env"]
    prior = archive("cells")
    assert env["corpus"]==prior["env"]["corpus"]
    assert env["external"]=={k:archive("canterbury")["env"]["external"][k] for k in EXTERNAL}
    first = run["rows"][0]
    for name,training in first["training"].items():
        ref = next(r for r in prior["rows"] if r["training"]==training)
        for part in ("validation","test"):
            for k in ("bpb","correct"):
                assert ref[part]["scores"]["base"][k]==first["streams"][part]["scores"][name][k]
    for part in ("validation","test","no_tree"):
        assert report[part]["retuned"]["better"]==3
    assert report["test"]["retuned"]["gained"]==153799
    assert report["test"]["retuned"]["lost"]==146978
    assert sum(report[p]["retuned"]["bpb"]<report[p]["silu"]["bpb"] for p in EXTERNAL)==2
    run["rows"][-1]["training"]["retuned"]["fit"]["first_batch"] = "e"*64
    with pytest.raises(ValueError,match="windows"):
        summarize(run)


def test_mismatched_scaling_seeds_are_rejected(tmp_path):
    import json
    from .scale import evaluate
    from .test_scaling import archive
    from .summarize import summarize
    record = archive("local11m")
    record["rows"][1]["training"]["seed"] = 149
    with pytest.raises(ValueError,match="Incomplete scaling"):
        summarize(record)
    paths = [tmp_path/f"pair{s}.safetensors" for s in [37,149]]
    for p,r in zip(paths,record["rows"][:2],strict=True):
        p.with_suffix(".json").write_text(json.dumps(dict(**r["training"],corpus={})))
    with pytest.raises(ValueError,match="matched training seed"):
        evaluate(paths,None,texts=[tmp_path/"no-file"])
