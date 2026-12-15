"""MSAPairWeightedAveraging on the H100 at a token count that is not a multiple of 128 / an odd depth (a design model's 64-token bucket):
the cuda backend pads to whole tiles (masked keys, dropped rows) and equals the pytorch reference within the engine tolerance."""

import pytest
import torch

from foldjet_engine.modules import MSAPairWeightedAveraging

pytestmark = [pytest.mark.gpu]
_H100 = torch.cuda.is_available() and torch.cuda.get_device_capability() == (9, 0)


@pytest.mark.skipif(not _H100, reason="H100")
@pytest.mark.parametrize(("s", "n"), [(2, 192), (3, 192), (4, 320), (5, 64), (1, 256)])
@torch.no_grad()
def test_padded_tiles_equal_the_reference(s: int, n: int) -> None:
    torch.manual_seed(0)
    ref = MSAPairWeightedAveraging(64, 128, 8, 32, backend="pytorch").cuda().eval()
    cu = MSAPairWeightedAveraging(64, 128, 8, 32, backend="cuda").cuda().eval()
    cu.load_state_dict(ref.state_dict())
    msa = torch.randn(1, s, n, 64, device="cuda").bfloat16()
    pair = torch.randn(1, n, n, 128, device="cuda").bfloat16()
    mask = torch.ones(1, n, dtype=torch.bool, device="cuda")
    mask[:, -7:] = False
    assert cu._supports_cuda(msa, pair, mask) is None
    want = ref(msa, pair, mask).float()
    got = cu(msa, pair, mask).float()
    assert got.shape == msa.shape
    keep = mask[0]
    err = (got[:, :, keep] - want[:, :, keep]).norm() / want[:, :, keep].norm()
    assert err < 2e-2
