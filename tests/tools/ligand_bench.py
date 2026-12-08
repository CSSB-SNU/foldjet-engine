"""LigandMPNN benchmark: the ORIGINAL (dauparas/LigandMPNN ``model.score``) against ours, CUDA-graph replay time only.

usage: python ligand_bench.py L [M=25] [eval|train|both] [variants comma list]

Inputs: a random-walk backbone (3.8 A CA steps) with M ligand atoms per residue picked by the original's own ``get_nearest_neighbours`` from a
synthetic ligand cloud near the chain; B = 1. Eval: ``score(use_sequence=True)`` of the original (fp32, the way it ships; bf16 autocast too)
against ours (pytorch fp32 / bf16 autocast, triton bf16 autocast), features included on both sides (the PDB parsing and the nearest-ligand-atom
selection are host-side preprocessing on both). Train: the original's modules driven by autograd (it ships no training code) with dropout 0.1
and coordinate noise 0.2, against ours; loss = mean NLL of the native sequence; one step = forward + backward.
"""

import gc
import os
import sys
import time
import warnings

import torch

warnings.filterwarnings("ignore")
sys.path.insert(0, os.path.dirname(__file__))
UP = os.environ["FOLDJET_UPSTREAM_LIGAND"]
sys.path.insert(0, UP)
from data_utils import get_nearest_neighbours  # noqa: E402
from model_utils import ProteinMPNN as Original  # noqa: E402

from foldjet_engine.modules.mpnn.ligand import LigandMPNN  # noqa: E402

dev = "cuda"
if os.environ.get("LIGAND_BENCH_NO_LIGAND_TABLES"):  # A/B: the ligand kernels at their decorator defaults (no pretuned table entries)
    from foldjet_engine.kernels import _launch_config

    _table = _launch_config.table
    _launch_config.table = lambda family, gpu: {} if family.startswith("mpnn_ligand") else _table(family, gpu)


def synthetic(L: int, M: int, seed: int = 0):
    g = torch.Generator(device=dev)
    g.manual_seed(seed)
    step = torch.randn(1, L, 3, device=dev, generator=g)
    ca = torch.cumsum(3.8 * step / step.norm(dim=-1, keepdim=True), dim=1)
    off = torch.randn(1, L, 4, 3, device=dev, generator=g)
    off[:, :, 1] = 0.0
    X = ca[:, :, None] + off
    n_lig = max(60, L // 4)
    cloud_idx = torch.randint(0, L, (n_lig,), device=dev, generator=g)
    cloud = ca[0, cloud_idx] + 6.0 * torch.randn(n_lig, 3, device=dev, generator=g)
    cloud_t = torch.tensor([6, 7, 8, 16, 15, 9], device=dev)[torch.randint(0, 6, (n_lig,), device=dev, generator=g)]
    N_, CA_, C_ = X[0, :, 0], X[0, :, 1], X[0, :, 2]
    CB = -0.58273431 * torch.cross(CA_ - N_, C_ - CA_, dim=-1) + 0.56802827 * (CA_ - N_) - 0.54067466 * (C_ - CA_) + CA_
    mask = torch.ones(L, device=dev, dtype=torch.int32)
    Y, Y_t, Y_m, _ = get_nearest_neighbours(CB, mask, cloud, cloud_t.int(), torch.ones(n_lig, device=dev, dtype=torch.int32), M)
    S = torch.randint(0, 20, (1, L), device=dev, generator=g)
    R = torch.arange(L, device=dev, dtype=torch.int32)[None]
    fd = dict(
        X=X, S=S, mask=mask[None], chain_labels=(R >= L // 2).int(), R_idx=R, Y=Y[None], Y_t=Y_t[None], Y_m=Y_m[None],
        chain_mask=torch.ones(1, L, device=dev, dtype=torch.int32), batch_size=1, symmetry_residues=[[]],
        randn=torch.randn(1, L, device=dev, generator=g),
    )
    return fd


def graph_time(step, reps=20):
    """(graph ms, peak GiB, eager-capture ok) of ``step``; only the CUDA-graph replay time is reported."""
    s = torch.cuda.Stream()
    with torch.cuda.stream(s):
        for _ in range(3):
            step()
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    base = torch.cuda.memory_allocated()
    gr = torch.cuda.CUDAGraph()
    with torch.cuda.graph(gr):
        step()
    for _ in range(3):
        gr.replay()
    torch.cuda.synchronize()
    peak = (torch.cuda.max_memory_allocated() - base) / 2**30
    t = time.perf_counter()
    for _ in range(reps):
        gr.replay()
    torch.cuda.synchronize()
    ms = (time.perf_counter() - t) / reps * 1e3
    del gr
    return ms, peak


def build(variant: str, ck, fd, train: bool):
    M = ck["atom_context_num"]
    if variant.startswith("orig"):
        m = Original(node_features=128, edge_features=128, hidden_dim=128, num_encoder_layers=3, num_decoder_layers=3,
                     k_neighbors=ck["num_edges"], device=dev, atom_context_num=M, model_type="ligand_mpnn",
                     augment_eps=0.2 if train else 0.0, dropout=0.1 if train else 0.0)
        m.load_state_dict(ck["model_state_dict"])
        m = m.to(dev).train(train)
        amp = torch.bfloat16 if "bf16" in variant else None

        def fwd():
            lp = m.score(fd, use_sequence=True)["log_probs"]
            return lp

        if "compile" in variant:  # torch.compile of the original (the capture below is the CUDA graph around it)
            fwd = torch.compile(fwd, dynamic=False)
    else:
        backend = variant.split()[1]
        amp = torch.bfloat16 if "bf16" in variant else None
        from foldjet_engine.modules.mpnn.ligand_dauparas import ligand_config_from_checkpoint, load_ligand_state_dict

        cfg = ligand_config_from_checkpoint(ck, dropout=0.1 if train else 0.0, coordinate_noise=0.2 if train else 0.0)
        m = LigandMPNN(cfg, backend=backend)
        load_ligand_state_dict(m, ck["model_state_dict"])
        m = m.to(dev).train(train)
        L = fd["S"].shape[1]
        order = torch.argsort((fd["mask"].float() + 1e-4) * fd["randn"].abs())
        inputs = dict(
            backbone=fd["X"], sequence=fd["S"].long(), residue_mask=fd["mask"].bool(), residue_index=fd["R_idx"].long(),
            chain_index=fd["chain_labels"].long(), decoding_order=order, patch_index=torch.arange(L, device=dev)[None],
            ligand_coordinates=fd["Y"], ligand_types=fd["Y_t"].long(), ligand_mask=fd["Y_m"].float(),
        )

        def fwd():
            return m(**inputs, return_log_prob=True)

        if "compile" in variant:
            fwd = torch.compile(fwd, dynamic=False)

    S = fd["S"].long()

    def step():
        with torch.autocast("cuda", dtype=amp or torch.bfloat16, enabled=amp is not None):
            if train:
                lp = fwd()
                loss = -lp.float().gather(-1, S[..., None]).mean()
            else:
                with torch.no_grad():
                    fwd()
        if train:
            loss.backward()

    return m, step


def main():
    L = int(sys.argv[1])
    M = int(sys.argv[2]) if len(sys.argv) > 2 else 25
    modes = {"eval": ["eval"], "train": ["train"], "both": ["eval", "train"]}[sys.argv[3] if len(sys.argv) > 3 else "eval"]
    ckpt = os.path.join(os.environ["FOLDJET_LIGAND_PARAMS"], f"ligandmpnn_v_32_010_{M}.pt")
    ck = torch.load(ckpt, map_location="cpu", weights_only=False)
    fd = synthetic(L, M)
    for mode in modes:
        train = mode == "train"
        variants = sys.argv[4].replace("_", " ").split(",") if len(sys.argv) > 4 else (
            ["orig fp32", "orig bf16", "ours pytorch fp32", "ours pytorch bf16", "ours triton bf16"]
        )
        for variant in variants:
            if variant.endswith("fp32") and variant.startswith("ours") and variant.split()[1] == "triton":
                continue
            torch.manual_seed(0)
            try:
                m, step = build(variant, ck, fd, train)
                ms, peak = graph_time(step)
                print(f"RESULT {mode} L={L} M={M} {variant:20s} graph {ms:9.3f} ms  peak {peak:6.2f} GiB", flush=True)
            except Exception as ex:  # noqa: BLE001
                print(f"RESULT {mode} L={L} M={M} {variant:20s} FAILED {type(ex).__name__}: {str(ex).splitlines()[0][:150]}", flush=True)
            m = step = None
            gc.collect()
            torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
