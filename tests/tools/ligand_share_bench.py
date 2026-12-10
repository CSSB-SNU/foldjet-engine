"""LigandMPNN scoring with and without sharing the atom-atom stack: compile + CUDA-graph replay time. One variant per process.

usage: python ligand_share_bench.py CASE VARIANT [M=25]
CASE:    4GYT | 1BC8 | 2GFB (the original's inputs) | small<L> (a 20-atom ligand) | mid<L> (a 40-atom ligand) |
         cloud<L> (ligand_bench.synthetic) | random<L> (every residue its own atoms: no sharing possible)
VARIANT: orig (the original's score, compiled, bf16 autocast) | ours (triton, no sharing) | shared (triton + share_ligand_context)
         ("ours" also runs against an older source tree on PYTHONPATH: the default path before / after)

Also prints the host-side cost of share_ligand_context (median wall time of eager calls with the inputs on the GPU and on the CPU).
"""

import os
import statistics
import sys
import time

import torch

sys.path.insert(0, os.path.dirname(__file__))
from ligand_bench import build, graph_time, synthetic  # noqa: E402
from ligand_reference import make_features  # noqa: E402

dev = "cuda"


def make_case(case: str, M: int):
    if case in ("4GYT", "1BC8", "2GFB"):
        return make_features(os.path.join(os.environ["FOLDJET_UPSTREAM_LIGAND"], "inputs", f"{case}.pdb"), M)
    kind = case.rstrip("0123456789")
    L = int(case[len(kind) :])
    fd = synthetic(L, M)
    if kind == "cloud":
        return fd
    from data_utils import get_nearest_neighbours

    g = torch.Generator(device=dev).manual_seed(1)
    X = fd["X"][0]
    if kind == "random":
        fd["Y"] = (X[None, :, 1:2] + 6.0 * torch.randn(1, L, M, 3, device=dev, generator=g)).contiguous()
        fd["Y_t"] = torch.randint(1, 119, (1, L, M), device=dev, generator=g, dtype=torch.int32)
        fd["Y_m"] = (torch.rand(1, L, M, device=dev, generator=g) < 0.8).int()
        return fd
    atoms = {"small": 20, "mid": 40}[kind]
    ligand = X[L // 2, 1] + 2.5 * torch.randn(atoms, 3, device=dev, generator=g)
    types = torch.tensor([6, 7, 8, 16], device=dev, dtype=torch.int32)[torch.randint(0, 4, (atoms,), device=dev, generator=g)]
    n, ca, c = X[:, 0], X[:, 1], X[:, 2]
    cb = -0.58273431 * torch.cross(ca - n, c - ca, dim=-1) + 0.56802827 * (ca - n) - 0.54067466 * (c - ca) + ca
    Y, Y_t, Y_m, _ = get_nearest_neighbours(cb, fd["mask"][0], ligand, types, torch.ones(atoms, device=dev, dtype=torch.int32), M)
    fd.update(Y=Y[None], Y_t=Y_t[None], Y_m=Y_m[None])
    return fd


def preprocessing(fd):
    """(sets, {device: median ms}) of share_ligand_context on this case."""
    from foldjet_engine.modules.mpnn import share_ligand_context

    out = {}
    for device in ("cuda", "cpu"):
        args = (fd["Y"].to(device), fd["Y_t"].long().to(device), fd["Y_m"].float().to(device))
        share_ligand_context(*args)
        torch.cuda.synchronize()
        times = []
        for _ in range(30):
            start = time.perf_counter()
            share = share_ligand_context(*args)
            torch.cuda.synchronize()
            times.append((time.perf_counter() - start) * 1e3)
        out[device] = statistics.median(times)
    return (share["ligand_set_atoms"].shape[0] if share else 0), out


def main():
    case, variant = sys.argv[1], sys.argv[2]
    M = int(sys.argv[3]) if len(sys.argv) > 3 else 25
    ck = torch.load(os.path.join(os.environ["FOLDJET_LIGAND_PARAMS"], f"ligandmpnn_v_32_010_{M}.pt"), map_location="cpu", weights_only=False)
    fd = make_case(case, M)
    extra = ""
    torch.manual_seed(0)
    if variant == "shared":
        sets, cost = preprocessing(fd)
        extra = f"  padded sets {sets or 'none (not shared)'}  preprocessing gpu {cost['cuda']:.3f} ms / cpu {cost['cpu']:.3f} ms"
        from foldjet_engine.modules.mpnn import share_ligand_context
        from foldjet_engine.modules.mpnn.ligand import LigandMPNN

        share = share_ligand_context(fd["Y"], fd["Y_t"].long(), fd["Y_m"].float())
        forward = LigandMPNN.forward
        LigandMPNN.forward = lambda self, **kwargs: forward(self, **kwargs, **share)
    _, step = build("orig compile bf16" if variant == "orig" else "ours triton compile bf16", ck, fd, False)
    rounds = [graph_time(step) for _ in range(5)]
    ms = statistics.median(r[0] for r in rounds)
    print(f"RESULT {case} L={fd['S'].shape[1]} M={M} {variant:7s} graph {ms:8.3f} ms  peak {rounds[0][1]:5.2f} GiB{extra}", flush=True)


if __name__ == "__main__":
    main()
