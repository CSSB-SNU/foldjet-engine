"""CUDA K-nearest-neighbour search against a brute-force fp64 search (bonded atoms first, padding last)."""

import pytest
import torch

from foldjet_engine.modules.atom_graph import knn_graph

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")


@pytest.mark.parametrize("B,P,K", [(1, 64, 32), (3, 1000, 32), (2, 4096, 16), (1, 20, 32)])
def test_same_neighbour_sets(B, P, K):
    torch.manual_seed(P)
    x = torch.rand(B, P, 3, device="cuda") * P ** (1 / 3) * 2.5
    amask = torch.rand(B, P, device="cuda") > 0.2
    bonded = torch.randint(-1, P, (B, P, 6), device="cuda")
    bonded = torch.where((bonded >= 0) & amask.gather(1, bonded.clamp(min=0).flatten(1)).view(B, P, 6) & amask[..., None], bonded, -1)
    nbr, valid = knn_graph(x, amask, bonded, K)

    d = torch.cdist(x.double(), x.double(), compute_mode="donot_use_mm_for_euclid_dist").masked_fill(~amask[:, None], float("inf"))
    flag = torch.zeros(B, P, P + 1, dtype=torch.bool, device="cuda").scatter_(2, torch.where(bonded >= 0, bonded, P), True)[..., :P]
    val, want = torch.where(flag, -1.0, d).topk(min(K, P), dim=-1, largest=False)
    want_valid = torch.isfinite(val) & amask[..., None]

    def as_set(i, m):
        return torch.zeros(B, P, P + 1, dtype=torch.bool, device="cuda").scatter_(2, torch.where(m, i, P), True)[..., :P]

    assert (valid.sum(-1) == want_valid.sum(-1)).all()
    differ = (as_set(nbr, valid) != as_set(want, want_valid)).any(-1) & amask
    assert differ.float().mean() <= 1e-3, f"{int(differ.sum())} atoms differ"  # fp32 against fp64 ties at the K-th place only
