"""LigandMPNN: parity with the ORIGINAL (dauparas/LigandMPNN) under its released weights, tiny / empty ligand contexts and gradients.

The parity tests need a checkout of https://github.com/dauparas/LigandMPNN named by ``FOLDJET_UPSTREAM_LIGAND`` (with prody importable) and a
directory of the released ``ligandmpnn_v_32_*_{25,16}.pt`` named by ``FOLDJET_LIGAND_PARAMS``; they are skipped without them. The shape and
gradient tests need only a GPU.
"""

import copy
import os
import sys

import pytest
import torch

from foldjet_engine.modules.mpnn.ligand import LigandMPNN, LigandMPNNConfig
from foldjet_engine.modules.mpnn.ligand_dauparas import ligand_config_from_checkpoint, load_ligand_state_dict

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")
ROOT = os.environ.get("FOLDJET_UPSTREAM_LIGAND")
PARAMS = os.environ.get("FOLDJET_LIGAND_PARAMS")
needs_original = pytest.mark.skipif(ROOT is None or PARAMS is None, reason="needs FOLDJET_UPSTREAM_LIGAND and FOLDJET_LIGAND_PARAMS")
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "tools"))


def _original(pdb: str, checkpoint: str):
    from ligand_reference import load_original, make_features

    model, ck = load_original(os.path.join(PARAMS, checkpoint))
    features = make_features(os.path.join(ROOT, "inputs", pdb), ck["atom_context_num"])
    return model, ck, features


def _ours_inputs(features, order, dtype=torch.float32):
    length = features["S"].shape[1]
    return dict(
        backbone=features["X"].to(dtype), sequence=features["S"].long(), residue_mask=features["mask"].bool(),
        residue_index=features["R_idx"].long(), chain_index=features["chain_labels"].long(), decoding_order=order.long(),
        patch_index=torch.arange(length, device=order.device)[None].contiguous(), ligand_coordinates=features["Y"].to(dtype),
        ligand_types=features["Y_t"].long(), ligand_mask=features["Y_m"].to(dtype),
    )


@needs_original
@pytest.mark.parametrize("checkpoint", ["ligandmpnn_v_32_005_25.pt", "ligandmpnn_v_32_010_25.pt", "ligandmpnn_v_32_020_25.pt",
                                        "ligandmpnn_v_32_030_25.pt", "ligandmpnn_v_32_010_16.pt"])
@pytest.mark.parametrize("pdb", ["1BC8.pdb", "4GYT.pdb"])
def test_fp64_matches_original(pdb, checkpoint):
    """The PyTorch backend in fp64 (``distance_epsilon=1e-6``, the original's ``sqrt(d^2 + eps)``) equals the original run in fp64."""
    original, ck, features = _original(pdb, checkpoint)
    with torch.no_grad():
        order = original.score(features, use_sequence=True)["decoding_order"]
    torch.set_default_dtype(torch.float64)
    float_orig = torch.Tensor.float
    torch.Tensor.float = lambda self: self.double()  # the original hard-codes .float() on its one-hot inputs
    try:
        original64 = original.double()
        fd64 = {k: (v.double() if torch.is_tensor(v) and v.is_floating_point() else v) for k, v in features.items()}
        with torch.no_grad():
            reference = original64.score(fd64, use_sequence=True)["log_probs"]
    finally:
        torch.Tensor.float = float_orig
        torch.set_default_dtype(torch.float32)
    model = LigandMPNN(ligand_config_from_checkpoint(ck, dropout=0.0, distance_epsilon=1e-6))
    load_ligand_state_dict(model, ck["model_state_dict"])
    model = model.cuda().double().eval()
    with torch.no_grad():
        output = model(**_ours_inputs(features, order, torch.float64), return_log_prob=True)
    assert (output - reference).abs().max().item() < 1e-9


@needs_original
@pytest.mark.parametrize("backend,autocast,tolerance", [("pytorch", False, 1e-3), ("pytorch", True, 2e-2), ("triton", True, 2e-2)])
@pytest.mark.parametrize("pdb,checkpoint", [("1BC8.pdb", "ligandmpnn_v_32_010_25.pt"), ("4GYT.pdb", "ligandmpnn_v_32_020_25.pt"),
                                            ("1BC8.pdb", "ligandmpnn_v_32_030_16.pt")])
def test_released_weights_match_original(pdb, checkpoint, backend, autocast, tolerance):
    """Mean |log-probability difference| to the original's fp32 forward (the shipped precision)."""
    original, ck, features = _original(pdb, checkpoint)
    with torch.no_grad():
        reference = original.score(features, use_sequence=True)
    model = LigandMPNN(ligand_config_from_checkpoint(ck, dropout=0.0), backend=backend)
    load_ligand_state_dict(model, ck["model_state_dict"])
    model = model.cuda().eval()
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16, enabled=autocast):
        output = model(**_ours_inputs(features, reference["decoding_order"]), return_log_prob=True)
    assert (output.float() - reference["log_probs"]).abs().mean().item() < tolerance


def _random_model(backend, atoms=25, dropout=0.0, **config):
    torch.manual_seed(0)
    model = LigandMPNN(LigandMPNNConfig(atom_context_num=atoms, dropout=dropout, coordinate_noise=0.0, **config), backend=backend).cuda()
    with torch.no_grad():
        for parameter in model.parameters():
            if parameter.dim() > 1:
                parameter.normal_(0.0, 0.05)
    return model


def _inputs(model, length, samples=1, seed=0):
    generator = torch.Generator(device="cuda")
    generator.manual_seed(seed)
    inputs = model.make_inputs(length=length, samples=samples, depth=None, dtype=torch.float32, device="cuda", generator=generator)
    inputs["residue_mask"] = torch.ones_like(inputs["residue_mask"])
    return inputs


@pytest.mark.parametrize("train", [False, True])
@pytest.mark.parametrize("atoms,length,samples", [(25, 64, 1), (16, 200, 2), (1, 40, 1), (3, 17, 1), (64, 48, 1), (25, 300, 1)])
def test_small_shapes_launch(atoms, length, samples, train):
    """Few ligand atoms, one atom, short chains, many atoms: the Triton backend launches (5090 shared memory limit) and tracks PyTorch."""
    outputs = {}
    for backend in ("pytorch", "triton"):
        model = _random_model(backend, atoms)
        model.train(train)
        inputs = _inputs(model, length, samples)
        with torch.autocast("cuda", dtype=torch.bfloat16), torch.set_grad_enabled(train):
            outputs[backend] = model(**inputs, return_log_prob=True)
        if train:
            outputs[backend].float().mean().backward()
            assert all(torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None)
    assert torch.isfinite(outputs["triton"]).all()
    if not train:
        assert (outputs["triton"].float() - outputs["pytorch"].float()).abs().mean().item() < 5e-2


@pytest.mark.parametrize("backend", ["pytorch", "triton"])
def test_no_ligand_atoms(backend):
    """No ligand (all slots masked, or no ligand tensors at all) evaluates through the context layers like the original does."""
    model = _random_model(backend).eval()
    inputs = _inputs(model, 96)
    masked = dict(inputs, ligand_mask=torch.zeros_like(inputs["ligand_mask"]))
    bare = {k: v for k, v in inputs.items() if not k.startswith("ligand")}
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
        a = model(**masked, return_log_prob=True).float()
        b = model(**bare, return_log_prob=True).float()
    assert torch.isfinite(a).all() and (a - b).abs().max().item() < 1e-2  # padded slots do not reach the output


def _gradients(model, inputs, autocast):
    model.zero_grad(set_to_none=True)
    with torch.autocast("cuda", dtype=torch.bfloat16, enabled=autocast):
        log_probs = model(**inputs, return_log_prob=True)
    loss = -log_probs.float().gather(-1, inputs["sequence"][..., None]).mean()
    loss.backward()
    return {n: p.grad.detach().double().clone() for n, p in model.named_parameters() if p.grad is not None}


@pytest.mark.parametrize("atoms,length", [(25, 128), (16, 96)])
def test_gradients_against_fp64(atoms, length):
    """Parameter gradients of the NLL: the Triton backend's relative error to the fp64 PyTorch gradients is no worse than the PyTorch
    backend's own bf16 error (per parameter group, up to a factor 2 of slack for the groups both get ~1e-2 wrong)."""
    reference_model = _random_model("pytorch", atoms).train()
    inputs = _inputs(reference_model, length)
    reference_model = reference_model.double()
    inputs64 = {k: (v.double() if torch.is_tensor(v) and v.is_floating_point() else v) for k, v in inputs.items()}
    reference = _gradients(reference_model, inputs64, False)
    errors = {}
    for backend in ("pytorch", "triton"):
        model = _random_model(backend, atoms).train()
        grads = _gradients(model, inputs, True)
        errors[backend] = {
            n: ((grads[n] - reference[n]).norm() / reference[n].norm().clamp_min(1e-12)).item() for n in reference if n in grads
        }
        assert set(grads) == set(reference), "the same parameters receive gradients"
    for name, error in errors["triton"].items():
        assert error < max(2.0 * errors["pytorch"][name], 5e-2), (name, error, errors["pytorch"][name])


def _relative_errors(grads, reference):
    return {n: ((grads[n] - reference[n]).norm() / reference[n].norm().clamp_min(1e-12)).item() for n in reference}


def _weighted_sum(handles, weights):
    return sum(weight * handle.double() for weight, handle in zip(weights, handles, strict=True))


def _check_kernel_backward(run, reference, tensors, monkeypatch):
    """``run(use_kernel)`` -> dict of gradients of the ligand Function; the kernel backward is no worse than twice the PyTorch bf16
    recompute's error to the fp64 ``reference`` (plus the 5e-2 slack both bf16 paths share)."""
    from foldjet_engine.modules.mpnn import ligand as lg

    errors = {}
    for kernel in (False, True):
        monkeypatch.setattr(lg, "_BACKWARD_KERNELS", kernel)
        grads = run()
        assert set(grads) == set(reference)
        errors[kernel] = _relative_errors(grads, reference)
    for name, error in errors[True].items():
        assert error < max(2.0 * errors[False][name], 5e-2), (name, error, errors[False][name])


@pytest.mark.parametrize("context", [False, True])
# the large cases give a program several tiles, so groups are cut by tile boundaries (the backward carries their sums)
@pytest.mark.parametrize("atoms,groups", [(25, 40), (16, 33), (1, 50), (64, 9), (3, 77), (25, 2000), (7, 3000), (100, 700), (128, 5), (1, 1)])
def test_message_backward_kernel(atoms, groups, context, monkeypatch):
    """``_LigandMessageReduce`` (atom-pair layer: one edge tensor; context layer: two) gradients against fp64 autograd of the reference."""
    from foldjet_engine.modules.mpnn import ligand as lg

    g = torch.Generator(device="cuda")
    g.manual_seed(1)
    r = lambda *s, sc=0.5: sc * torch.randn(*s, device="cuda", generator=g)  # noqa: E731
    edge_w = 384 if context else 256
    values = dict(x1=r(groups, atoms, 128), base=r(groups, 128), w1=r(128, edge_w, sc=0.05), w2=r(128, 128, sc=0.05), b2=r(128))
    if context:
        values["x2"] = r(groups, atoms, 128)
    mask = (torch.rand(groups, atoms, device="cuda", generator=g) < 0.8).float()
    mask[:, 0] = 1.0
    cotangent = r(groups, 128)
    names = list(values)

    def grads_of(function, dtype, autocast):
        leaves = {n: v.to(dtype).clone().requires_grad_(True) for n, v in values.items()}
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=autocast):
            out = function(leaves)
        (out.double() * cotangent.double()).sum().backward()
        return {n: leaves[n].grad.double() for n in names}

    reference = grads_of(
        lambda t: lg._message_reduce_reference(t["x1"], t.get("x2"), t["base"], mask.double(), t["w1"], t["w2"], t["b2"], 30.0), torch.float64, False
    )
    reference["w1"][:, :128] = 0.0  # the node-side block's gradient is not the Function's (it enters through ``base``)
    run = lambda: grads_of(  # noqa: E731
        lambda t: lg._LigandMessageReduce.apply(t["x1"].bfloat16(), t.get("x2") if "x2" not in t else t["x2"].bfloat16(), t["base"], mask, t["w1"], t["w2"], t["b2"], 30.0),
        torch.float32, True,
    )
    _check_kernel_backward(run, reference, names, monkeypatch)


@pytest.mark.parametrize("consumers", [1, 2, 3])
@pytest.mark.parametrize("atoms,residues", [(25, 12), (16, 20), (1, 30), (7, 15), (64, 3)])
def test_pair_backward_kernel(atoms, residues, consumers, monkeypatch):
    """``_LigandPairFeatures`` parameter gradients against fp64 autograd of the reference, with one, two (the two atom layers) and three
    consumers of the output (the backward sums their gradients)."""
    from foldjet_engine.modules.mpnn import ligand as lg

    g = torch.Generator(device="cuda")
    g.manual_seed(2)
    r = lambda *s, sc=0.5: sc * torch.randn(*s, device="cuda", generator=g)  # noqa: E731
    coords = 4.0 * r(1, residues, atoms, 3)
    values = dict(w_pair=r(128, 16, sc=0.3), gamma=1.0 + r(128, sc=0.1), beta=r(128, sc=0.1), w_y=r(128, 128, sc=0.05), b_y=r(128))
    cotangent = r(1, residues, atoms, atoms, 128)

    def grads_of(function, dtype, autocast):
        leaves = {n: v.to(dtype).clone().requires_grad_(True) for n, v in values.items()}
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=autocast):
            out = function(leaves)
        (out.double() * cotangent.double()).sum().backward()
        return {n: leaves[n].grad.double() for n in values}

    weights = [1.0, -0.5, 0.25][:consumers]
    reference = grads_of(
        lambda t: sum(weights) * lg._pair_features_reference(coords.double(), t["w_pair"], t["gamma"], t["beta"], t["w_y"], t["b_y"], 1e-5), torch.float64, False
    )
    run = lambda: grads_of(  # noqa: E731
        lambda t: _weighted_sum(lg._LigandPairFeatures.apply(coords, t["w_pair"], t["gamma"], t["beta"], t["w_y"], t["b_y"], 1e-5, consumers), weights), torch.float32, True
    )
    _check_kernel_backward(run, reference, list(values), monkeypatch)


def test_triton_train_step_with_grad_inputs():
    """The measurers mark every floating input of a training step ``requires_grad``: the Triton backend still runs (the ligand features
    give parameter gradients only; the coordinates and the mask are data) and the parameter gradients are finite."""
    model = _random_model("triton").train()
    inputs = _inputs(model, 80)
    for value in inputs.values():
        if torch.is_floating_point(value):
            value.requires_grad_(True)
    with torch.autocast("cuda", dtype=torch.bfloat16):
        assert model.unsupported(**inputs) is None
    with torch.autocast("cuda", dtype=torch.bfloat16):
        loss = model(**inputs, return_log_prob=True).float().mean()
    loss.backward()
    assert all(torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None)


@pytest.mark.parametrize("rows_limit", [10**9, 0])  # the compiled reference composition, and the compiled kernels
def test_compiled_training_matches_fp64(rows_limit, monkeypatch):
    """torch.compile of the triton training step runs, under both sides of TRITON_COMPILED_TRAIN_ROWS, with gradients as close to fp64 as
    the uncompiled PyTorch bf16 reference (the atom-pair op's fake once declared M rows instead of M * M, which only compile reads)."""
    from foldjet_engine.modules.mpnn import ligand

    monkeypatch.setattr(ligand, "TRITON_COMPILED_TRAIN_ROWS", rows_limit)
    torch.manual_seed(0)
    config = ligand.LigandMPNNConfig(dropout=0.0, coordinate_noise=0.0)
    reference = ligand.LigandMPNN(config, backend="pytorch").cuda()
    with torch.no_grad():
        for parameter in reference.parameters():
            parameter.normal_(0.0, 0.05)
    generator = torch.Generator(device="cuda").manual_seed(0)
    inputs = reference.make_inputs(length=96, samples=1, depth=None, dtype=torch.float32, device="cuda", generator=generator)

    def gradients(backend, dtype, compiled):
        model = copy.deepcopy(reference).to(dtype).set_backend(backend)
        model.train()
        forward = torch.compile(model, dynamic=False) if compiled else model
        selected = [module.backend for module in model.modules() if hasattr(module, "backend")]
        call = {k: v.to(dtype) if v.is_floating_point() else v for k, v in inputs.items()}
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=dtype == torch.float32):
            output = forward(**call)
        output.float().square().mean().backward()
        assert selected == [module.backend for module in model.modules() if hasattr(module, "backend")]  # the switch is undone
        return torch.cat([p.grad.double().flatten() for p in model.parameters() if p.grad is not None])

    exact = gradients("pytorch", torch.float64, False)
    baseline = (gradients("pytorch", torch.float32, False) - exact).norm() / exact.norm()
    error = (gradients("triton", torch.float32, True) - exact).norm() / exact.norm()
    assert error <= 1.5 * baseline, (float(error), float(baseline))


# --- sharing the atom-atom stack between residues with the same context atoms (inference) ---


def _shared_ligand(inputs, case, seed=0):
    """Ligand inputs where residues pick their atoms from a few sets, every residue in its own slot order; masked slots hold garbage."""
    batch, length, atoms = inputs["ligand_mask"].shape
    if case == "different":
        return inputs, batch * length
    g = torch.Generator(device="cuda").manual_seed(seed + 1)
    count = {"one": 1, "several": 5, "none": 1}[case]
    pool = inputs["backbone"].float().mean((0, 1, 2)) + 5.0 * torch.randn(count, atoms, 3, device="cuda", generator=g)
    types = torch.randint(1, 119, (count, atoms), device="cuda", generator=g)
    valid = torch.zeros(count, atoms, device="cuda", dtype=torch.bool)
    for i in range(count):
        valid[i, : 0 if case == "none" else max(1, atoms - 4 * i)] = True  # different numbers of atoms, some with none masked
    group = torch.randint(0, count, (batch * length,), device="cuda", generator=g)
    group[:count] = torch.arange(count, device="cuda")
    order = torch.argsort(torch.rand(batch * length, atoms, device="cuda", generator=g), dim=1)
    coordinates = torch.gather(pool[group], 1, order[..., None].expand(-1, -1, 3))
    element = torch.gather(types[group], 1, order)
    mask = torch.gather(valid[group], 1, order)
    coordinates = torch.where(mask[..., None], coordinates, 7.0 * torch.randn_like(coordinates))
    element = torch.where(mask, element, torch.randint_like(element, 0, 119))
    out = dict(
        inputs, ligand_coordinates=coordinates.reshape(batch, length, atoms, 3).contiguous(),
        ligand_types=element.reshape(batch, length, atoms).contiguous(), ligand_mask=mask.reshape(batch, length, atoms).float(),
    )
    return out, count


def _share(inputs, **kwargs):
    from foldjet_engine.modules.mpnn import share_ligand_context

    return share_ligand_context(inputs["ligand_coordinates"], inputs["ligand_types"], inputs["ligand_mask"], **kwargs)


def _score(model, inputs, autocast):
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16, enabled=autocast):
        return model(**inputs, return_log_prob=True).double()


def _doubled(inputs):
    return {k: v.double() if v.is_floating_point() else v for k, v in inputs.items()}


@pytest.mark.parametrize("case", ["one", "several", "different", "none"])
@pytest.mark.parametrize("atoms,length,samples", [(25, 96, 1), (16, 40, 3), (1, 64, 1)])
def test_shared_atom_stack(atoms, length, samples, case):
    """Sharing equals the per-residue path in fp64, and in bf16 both backends' error to fp64 is no worse than the PyTorch backend's."""
    reference = _random_model("pytorch", atoms).eval().double()
    inputs, count = _shared_ligand(_inputs(reference, length, samples), case)
    share = _share(inputs, max_fraction=100.0)
    sets, index = share["ligand_set_atoms"], share["ligand_atom_index"]
    if case != "different" and not (case == "several" and atoms == 1):  # (one atom: the five sets have one atom each, still five)
        assert sets.shape[0] == max(8, 1 << (count - 1).bit_length())
    mask = inputs["ligand_mask"]
    for name in ("ligand_coordinates", "ligand_types", "ligand_mask"):  # every residue's valid atoms come back through the two indices
        tensor = inputs[name]
        flat = tensor.reshape(-1, *tensor.shape[3:])
        back = flat[sets.flatten()][index.flatten()].reshape(tensor.shape)
        keep = mask > 0 if name != "ligand_mask" else torch.ones_like(mask, dtype=torch.bool)
        assert torch.equal(back[keep], tensor[keep])
    exact = _score(reference, _doubled(inputs), False)
    shared64 = _score(reference, dict(_doubled(inputs), **share), False)
    assert (shared64 - exact).abs().max().item() < 1e-10
    errors = {}
    for backend in ("pytorch", "triton"):
        model = _random_model(backend, atoms).eval()
        for shared in (False, True):
            output = _score(model, dict(inputs, **(share if shared else {})), True)
            errors[backend, shared] = (output - exact).abs().mean().item()
    for key, error in errors.items():
        assert error <= max(1.3 * errors["pytorch", False], 1e-4), (key, errors)


def test_share_groups_exactly():
    """Sets, not sequences: slot order and the content of masked slots do not matter; a moved atom, another element or one atom fewer do."""
    model = _random_model("pytorch")
    inputs, _ = _shared_ligand(_inputs(model, 64), "one")
    assert _share(inputs)["ligand_set_atoms"].shape == (8, 25)
    inputs["ligand_coordinates"][0, 3] += 1e-3
    inputs["ligand_types"][0, 7] = (inputs["ligand_types"][0, 7] % 118) + 1
    inputs["ligand_mask"][0, 11, int(inputs["ligand_mask"][0, 11].argmax())] = 0.0
    share = _share(inputs)
    group = share["ligand_atom_index"][0, :, 0] // 25
    assert group.unique().numel() == 4
    assert len({int(group[i]) for i in (0, 3, 7, 11)}) == 4
    # all different: not worth it
    assert _share(_inputs(model, 64)) == {}


def test_sharing_ignored_outside_inference():
    """Training mode, and eval with grad enabled, run the per-residue path whatever indices are passed."""
    model = _random_model("pytorch")
    inputs, _ = _shared_ligand(_inputs(model, 48), "several")
    wrong = {"ligand_set_atoms": torch.zeros(8, 25, dtype=torch.long, device="cuda"),
             "ligand_atom_index": torch.zeros_like(inputs["ligand_types"])}
    for training, grad in ((True, True), (True, False), (False, True)):
        model.train(training)
        with torch.set_grad_enabled(grad):
            assert torch.equal(model(**inputs), model(**inputs, **wrong))
    model.eval()
    with torch.no_grad():
        assert not torch.equal(model(**inputs), model(**inputs, **wrong))
        with pytest.raises(ValueError):
            model(**inputs, ligand_set_atoms=wrong["ligand_set_atoms"])


def test_shared_compiled_cuda_graph():
    """torch.compile + CUDA graph: the indices are inputs of the captured graph, so new ligands (same shapes) replay correctly."""
    model = _random_model("triton").eval()
    base = _inputs(model, 128)
    first, _ = _shared_ligand(base, "several", seed=0)
    second, _ = _shared_ligand(base, "several", seed=5)
    live = {k: v.clone() for k, v in dict(first, **_share(first)).items()}
    forward = torch.compile(model, dynamic=False)

    def run():
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
            return forward(**live, return_log_prob=True)

    for _ in range(2):
        run()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        output = run()
    for ligand in (first, second, first):
        for name, value in dict(ligand, **_share(ligand)).items():
            live[name].copy_(value)
        graph.replay()
        torch.cuda.synchronize()
        reference = _score(model, ligand, True)
        assert (output.double() - reference).abs().mean().item() < 1e-2


@needs_original
@pytest.mark.parametrize("pdb", ["1BC8.pdb", "4GYT.pdb", "2GFB.pdb"])
@pytest.mark.parametrize("checkpoint", ["ligandmpnn_v_32_010_25.pt", "ligandmpnn_v_32_020_16.pt"])
def test_shared_released_weights(pdb, checkpoint):
    """Released weights on the original's structures: sharing equals the per-residue path in fp64; bf16 error to fp64 no worse than
    1.2 x the PyTorch backend's without sharing."""
    _, ck, features = _original(pdb, checkpoint)
    order = torch.argsort((features["mask"].float() + 1e-4) * features["randn"].abs())
    inputs = _ours_inputs(features, order)
    share = _share(inputs, max_fraction=100.0)  # force the shared path on 1BC8 too
    cfg = ligand_config_from_checkpoint(ck, dropout=0.0)
    models = {}
    for backend in ("pytorch", "triton"):
        models[backend] = LigandMPNN(cfg, backend=backend)
        load_ligand_state_dict(models[backend], ck["model_state_dict"])
        models[backend] = models[backend].cuda().eval()
    reference = copy.deepcopy(models["pytorch"]).double()
    exact = _score(reference, _doubled(inputs), False)
    assert (_score(reference, dict(_doubled(inputs), **share), False) - exact).abs().max().item() < 1e-9
    errors = {
        (backend, shared): (_score(model, dict(inputs, **(share if shared else {})), True) - exact).abs().mean().item()
        for backend, model in models.items() for shared in (False, True)
    }
    for key, error in errors.items():
        assert error <= max(1.2 * errors["pytorch", False], 1e-4), (key, errors)
