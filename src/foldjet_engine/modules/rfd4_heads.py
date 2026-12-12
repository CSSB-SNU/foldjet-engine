"""RFD4-Proteina's output heads and training losses on the engine's H100 kernels (``kernels/rfd4_heads/cuda``).

* :func:`connect_heads`: the ``ca_linear``, ``local_latents_linear`` and ``sequence_readout`` heads of a ``LocalLatentsTransformer``
  (each RMSNorm + bias-free Linear, all on the trunk output) as one row-norm kernel and one GEMM (the RMSNorm weights folded into
  the Linear weights), computed at the first head call and handed out to the other two;
* :func:`connect_loss`: upstream ``ProductSpaceFlowMatcher.compute_loss`` (velocity parameterization; flow matching on both modes,
  signed volume, sequence and insertion cross entropy) as three kernels forward and three backward, the per-example values and
  log-only terms as upstream returns them.

Anything the kernels do not serve runs upstream's code. The gradients land in upstream's own parameters.
"""

from __future__ import annotations

import torch


def _ops():
    from foldjet_engine.kernels.rfd4_heads.cuda import ops

    return ops


def _bf16_autocast() -> bool:
    return torch.is_autocast_enabled("cuda") and torch.get_autocast_dtype("cuda") == torch.bfloat16


def _head(module: torch.nn.Module) -> tuple | None:
    """(rms norm, Linear) of a Sequential(RMSNorm with weight, bias-free Linear), else None."""
    if not isinstance(module, torch.nn.Sequential) or len(module) != 2:
        return None
    norm, lin = module[0], module[1]
    if not isinstance(norm, torch.nn.RMSNorm) or norm.weight is None or not isinstance(lin, torch.nn.Linear) or lin.bias is not None:
        return None
    return norm, lin


def connect_heads(network: torch.nn.Module) -> bool:
    """Compute the network's output heads on the engine (see the module docstring); False if they are not served."""
    names = ["ca_linear", "local_latents_linear"]
    if getattr(network, "sequence_readout_enabled", False):
        names.append("sequence_readout")
    parts = [_head(getattr(network, name, None)) for name in names]
    if any(p is None for p in parts):
        return False
    eps = {p[0].eps for p in parts}
    if len(eps) != 1 or None in eps:
        return False
    if getattr(network, "_foldjet_heads", False):
        return True
    ops = _ops()
    eps_v = float(next(iter(eps)))
    n_grad = 2 if (len(names) == 3 and getattr(network, "sequence_readout_detach", True)) else len(names)
    modules = [getattr(network, name) for name in names]
    upstream = [m.forward for m in modules]
    state: dict = {}

    def key(x: torch.Tensor) -> tuple:
        return (x.data_ptr(), tuple(x.shape))

    def compute(s: torch.Tensor) -> None:
        shape = s.shape
        outs = ops.heads(s.reshape(-1, shape[-1]).contiguous(), eps_v, [p[0].weight for p in parts], [p[1].weight for p in parts],
                         n_grad)
        state.clear()
        state["key"] = key(s)
        for name, out in zip(names, outs, strict=True):
            state[name] = out.view(*shape[:-1], out.shape[-1])

    def served(s: torch.Tensor) -> bool:
        return (s.is_cuda and s.dtype == torch.bfloat16 and s.dim() >= 2 and _bf16_autocast() and ops.supported(s.device) is None)

    def make(i: int):  # noqa: ANN202
        name = names[i]

        def forward(x: torch.Tensor) -> torch.Tensor:
            if state.get("key") == key(x) and name in state:
                return state.pop(name)
            if name == "local_latents_linear" and served(x):   # upstream calls this head first
                compute(x)
                return state.pop(name)
            return upstream[i](x)

        return forward

    for i, m in enumerate(modules):
        m.forward = make(i)
        m._foldjet_upstream_forward = upstream[i]  # noqa: SLF001
    network._foldjet_heads = True  # noqa: SLF001
    return True


def connect_loss(fm: object, network: torch.nn.Module) -> bool:
    """Compute ``fm.compute_loss`` on the engine where it serves the batch (see the module docstring)."""
    if getattr(fm, "_foldjet_loss", False):
        return True
    modes = list(getattr(fm, "data_modes", []))
    if sorted(modes) != ["bb_ca", "local_latents"] or dict(getattr(network, "output_param", {})) != {"bb_ca": "v", "local_latents": "v"}:
        return False
    for mode in modes:
        if type(fm.base_flow_matchers[mode]).__name__ != "RDNFlowMatcher":
            return False
    ops = _ops()
    upstream = fm.compute_loss

    def fallback(batch: dict, nn_out: dict, reason: str) -> dict:
        fm._foldjet_loss_fallback = reason  # noqa: SLF001
        return upstream(batch, nn_out)

    def compute_loss(batch: dict, nn_out: dict) -> dict:
        from atomworks.ml.conditions import C_SEQ
        from rfproteina.encoding import UNIFIED_ATOM37_ENCODING

        vca, vll = nn_out["bb_ca"].get("v"), nn_out["local_latents"].get("v")
        if vca is None or vll is None or vca.dtype != torch.bfloat16 or vll.dtype != torch.bfloat16 or ops.supported(vca.device):
            return fallback(batch, nn_out, "velocity outputs (bf16, H100)")
        if not (vca.is_contiguous() and vll.is_contiguous()):
            return fallback(batch, nn_out, "non-contiguous outputs")
        pad = batch["padding_mask"]
        b, n = pad.shape
        sv_w = float(fm.signed_volume_weight)
        tet = batch.get("tetrahedral_vertices")
        if sv_w > 0 and (tet is None or tet.dtype != torch.int64):
            return fallback(batch, nn_out, "tetrahedral_vertices")
        cfg = fm.cfg_exp.loss.get("sequence_prediction")
        logit = nn_out.get("sequence", {}).get("logits")
        seq_on = bool(cfg is not None and cfg.get("enabled", False) and logit is not None)
        if seq_on and (logit.dtype != torch.bfloat16 or logit.stride(-1) != 1):
            return fallback(batch, nn_out, "sequence logits")
        ins = nn_out.get("insertion", {}).get("logits")
        src = batch.get("insertion_source_idx")
        ins_on = ins is not None and src is not None
        if ins_on and ins.dtype != torch.bfloat16:
            return fallback(batch, nn_out, "insertion logits")
        lw = batch.get("loss_weight")

        def fl(x: torch.Tensor) -> torch.Tensor:
            return x.float().contiguous()

        def bl(x: torch.Tensor) -> torch.Tensor:
            return x.bool().contiguous()

        t_src = cfg.get("t_source", "local_latents") if seq_on else "local_latents"
        dense = [fl(batch["x_t"]["bb_ca"]), fl(batch["x_1"]["bb_ca"]), fl(batch["x_t"]["local_latents"]),
                 fl(batch["x_1"]["local_latents"]), fl(batch["t"]["bb_ca"]), fl(batch["t"]["local_latents"]), bl(pad),
                 bl(batch["is_in_context_conditioning"]), bl(batch["supports_local_latent"]), bl(batch["is_resolved_mask"]),
                 None if lw is None else fl(lw), batch["residue_type"].contiguous() if seq_on else None,
                 batch[C_SEQ.full_name].contiguous() if (seq_on and C_SEQ.full_name in batch) else None,
                 tet.contiguous() if sv_w > 0 else None]
        spec = {
            "pad": dense[6],
            "dense": dense,
            "f": [float(cfg.get("t_min", 0.0)) if seq_on else 0.0, float(cfg.get("t_max", 1.0)) if seq_on else 1.0,
                  float(cfg.get("weight", 1.0)) if seq_on else 1.0, sv_w],
            "iv": [int(UNIFIED_ATOM37_ENCODING.token_to_idx["<M>"]), int(seq_on), int(t_src == "local_latents")],
            "src": src.int().contiguous() if ins_on else None,
        }
        fm._foldjet_loss_fallback = None  # noqa: SLF001
        l_ca, l_ll, l_seq, l_ins, l_sv, seq_ce, seq_acc, ins_ce, ins_acc = ops.losses(
            vca, vll, logit if seq_on else None, ins if ins_on else None, spec)
        out = {"bb_ca": l_ca, "local_latents": l_ll}
        if ins_on:
            out.update({"insertion_prediction": l_ins, "insertion_ce_justlog": ins_ce, "insertion_accuracy_justlog": ins_acc})
        if seq_on:
            out.update({"sequence_prediction": l_seq, "sequence_prediction_ce_justlog": seq_ce,
                        "sequence_prediction_accuracy_justlog": seq_acc})
        if sv_w > 0:
            out["signed_volume"] = l_sv
        return out

    fm.compute_loss = compute_loss
    fm._foldjet_upstream_compute_loss = upstream  # noqa: SLF001
    fm._foldjet_loss = True  # noqa: SLF001
    return True


def norm_linear(norm: torch.nn.Module, lin: torch.nn.Module, x: torch.Tensor) -> torch.Tensor:
    """``lin(norm(x))`` for an RMSNorm with weight and a bias-free Linear (the recycle projections): the heads' kernels (row norm,
    one GEMM) where they serve x, else upstream's modules."""
    ops = _ops()
    if (isinstance(norm, torch.nn.RMSNorm) and norm.weight is not None and norm.eps is not None and isinstance(lin, torch.nn.Linear)
            and lin.bias is None and x.is_cuda and x.dtype == torch.bfloat16 and _bf16_autocast() and ops.supported(x.device) is None):
        shape = x.shape
        (y,) = ops.heads(x.reshape(-1, shape[-1]).contiguous(), float(norm.eps), [norm.weight], [lin.weight], 1)
        return y.reshape(*shape[:-1], y.shape[-1])
    return lin(norm(x))
