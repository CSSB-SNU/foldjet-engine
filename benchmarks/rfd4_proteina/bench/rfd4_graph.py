"""The RFD4-Proteina trunk recycle loop (``LocalLatentsTransformer._run_trunk``) on CUDA graphs, with the engine trunk.

Same contract and statements as upstream ``_run_trunk``::

    s, z = 0, 0
    for cycle in range(n_recycle):
        z_in = (z_init + z_cycle_proj(z_cycle_norm(z))).contiguous();  s_in = s_init + s_cycle_proj(s_cycle_norm(s))
        grad_on = grad enabled and cycle >= n_recycle - grad_k
        if cycle > 0 and condition_remaining:  c = transition_c_2(transition_c_1(cond_factory({..., recycle_remaining}))))
        s, z = trunk(s_in, z_in, c, mask);  detached when not grad_on

Here one cycle (the recycle projections + the trunk) is captured twice per (B, N): a no-grad CUDA graph, replayed for every no-grad cycle
(inputs copied into its static buffers), and the grad cycle through ``torch.cuda.make_graphed_callables`` (forward and backward graphs
joined to autograd, so the gradients of s_init / z_init / c and of every parameter come back as in eager, and the heads / loss stay outside
the graphs). The cond factory runs eagerly between cycles (its output is copied in). The random parts (n_recycle, the condition draw) are
the caller's / upstream's, untouched: the draw is taken exactly as upstream does it (``torch.rand(())`` on the global generator).
Supported as upstream's release config: recycle.grad "last" (grad_k 1), no recycle checkpointing. The grad cycle returns s with grad and z
detached (upstream's forward discards the final z: ``s, _z = self._run_trunk(...)``).
"""

from __future__ import annotations

import torch

import rfd4_engine
import rfd4_tok


class GraphedTrunk:
    def __init__(self, model, attn_blocks, pair_blocks, compiled_pairs=None):
        """``model``: the object holding s/z_cycle_norm/proj, cond_factory, transition_c_1/2 and the recycle settings (the upstream
        LocalLatentsTransformer); ``attn_blocks``: its transformer_layers after the engine patches (use_engine_attn_bias,
        use_trunk_shared_bias, rfd4_tok.use_engine_token_block); ``pair_blocks``: the PairReprUpdate list (engine-patched), called through
        ``compiled_pairs`` when given."""
        self.m = model
        self.A = list(attn_blocks)
        self.P = list(compiled_pairs if compiled_pairs is not None else pair_blocks)
        self.pair_modules = list(pair_blocks)   # the modules owning the pair-update parameters (P may hold their compiled wrappers)
        self.L = len(self.A)
        self.groups = rfd4_engine.trunk_groups(self.L)
        self._cache = {}

    # one cycle, the statements of the loop body (the graphs record exactly this)
    def trunk(self, s, z, c, mask):
        cm = rfd4_tok.cond_mods(self.A, c)
        for grp in self.groups:
            biases, z = rfd4_engine.shared_biases(z, mask, [self.A[i] for i in grp])
            for i, bb in zip(grp, biases):
                s = self.A[i](s, bb, cm[i], mask)
            if grp[-1] < self.L - 1:
                z = self.P[grp[-1] // 2](s, z, mask)
        return s, z

    def _cycle(self, s, z, s_init, z_init, c, mask):
        m = self.m
        with torch.autocast("cuda", dtype=torch.bfloat16, cache_enabled=False):
            z_in = (z_init + m.z_cycle_proj(m.z_cycle_norm(z))).contiguous()
            s_in = s_init + m.s_cycle_proj(m.s_cycle_norm(s))
            return self.trunk(s_in, z_in, c, mask)

    def _build(self, s_init, z_init, c, mask):
        key = (tuple(s_init.shape), tuple(z_init.shape), tuple(c.shape), s_init.dtype, z_init.dtype, c.dtype)
        if key in self._cache:
            return self._cache[key]
        st = {"s": torch.zeros_like(s_init), "z": torch.zeros_like(z_init), "si": torch.zeros_like(s_init), "zi": torch.zeros_like(z_init),
              "c": torch.zeros_like(c), "mask": mask.clone()}
        # grad cycle: forward + backward graphs joined to autograd (s with grad; z copied out detached)
        zout = torch.zeros_like(z_init)
        outer = self

        class GradCycle(torch.nn.Module):
            """An nn.Module so make_graphed_callables sees every parameter the cycle uses (a plain function's parameters are not
            tracked: their gradients would be dropped)."""

            def __init__(self):
                super().__init__()
                m = outer.m
                self.attn = torch.nn.ModuleList(outer.A)
                self.pairs = torch.nn.ModuleList(outer.pair_modules)
                self.rec = torch.nn.ModuleList([m.s_cycle_norm, m.s_cycle_proj, m.z_cycle_norm, m.z_cycle_proj])

            def forward(self, s, z, s_init_, z_init_, c_, mask_):
                s_o, z_o = outer._cycle(s, z, s_init_, z_init_, c_, mask_)
                zout.copy_(z_o.detach())
                return s_o

        grad_cycle = GradCycle()
        pool = torch.cuda.graph_pool_handle()   # shared by the grad graphs and the no-grad graph (below)
        sample = (torch.zeros_like(s_init), torch.zeros_like(z_init), s_init.detach().clone().requires_grad_(s_init.requires_grad),
                  z_init.detach().clone().requires_grad_(z_init.requires_grad), c.detach().clone().requires_grad_(c.requires_grad),
                  mask.clone())
        # make_graphed_callables refuses an enclosing autocast with its weight-cast cache on (Lightning's bf16-mixed default); the
        # cycle sets its own autocast (cache off) inside, so the capture runs under a cache-off autocast and the replays are unaffected
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=torch.is_autocast_enabled("cuda"), cache_enabled=False):
            torch.cuda.empty_cache()   # warm-up blocks cached outside the graph pool would otherwise sit unused
            graphed = torch.cuda.make_graphed_callables(grad_cycle, sample, pool=pool)
        # the no-grad cycle graph, captured AFTER the grad graphs into the same pool: the two never run at the same time (the no-grad
        # outputs are cloned out at once), so it reuses the grad graphs' freed intermediates. Captured first instead, its pool would hold
        # its working set while make_graphed_callables warms up eagerly (one full training cycle): +5 GiB at the peak, B 16 out of memory.
        def ng():
            with torch.no_grad():
                return self._cycle(st["s"], st["z"], st["si"], st["zi"], st["c"], st["mask"])
        side = torch.cuda.Stream(); side.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(side):
            for _ in range(2):
                ng()
        torch.cuda.current_stream().wait_stream(side)
        gr = torch.cuda.CUDAGraph()
        with torch.cuda.graph(gr, pool=pool):
            so, zo = ng()
        self._cache[key] = (st, gr, so, zo, graphed, zout)
        return self._cache[key]

    def run_trunk(self, input: dict, s_init, z_init, c, seq_mask):
        """``LocalLatentsTransformer._run_trunk`` (release settings) with the cycles replayed from CUDA graphs."""
        m = self.m
        assert m.recycle_enabled and m.recycle_grad == "last" and not m.recycle_checkpoint
        n_recycle = max(1, int(input.get("n_recycle", 1)))
        condition_remaining = m.condition_on_recycle_remaining and n_recycle > 1
        if condition_remaining:   # upstream's draw, same generator and order
            condition_remaining = (bool(torch.rand(()) < m.recycle_condition_probability) if m.training
                                   else input.get("condition_on_recycle_remaining", True))
        st, gr, so, zo, graphed, zout = self._build(s_init, z_init, c, seq_mask)
        st["mask"].copy_(seq_mask)
        s = z = None
        for cycle in range(n_recycle):
            grad_on = torch.is_grad_enabled() and cycle >= n_recycle - 1
            with torch.set_grad_enabled(grad_on):
                if cycle > 0 and condition_remaining:
                    c = m.cond_factory({**input, "recycle_remaining": n_recycle - cycle - 1})
                    c = m.transition_c_2(m.transition_c_1(c, seq_mask), seq_mask)
            sp = torch.zeros_like(s_init) if s is None else s
            zp = torch.zeros_like(z_init) if z is None else z
            if not grad_on:
                with torch.no_grad():
                    st["s"].copy_(sp); st["z"].copy_(zp); st["si"].copy_(s_init); st["zi"].copy_(z_init); st["c"].copy_(c)
                gr.replay()
                s, z = so.clone(), zo.clone()
            else:
                s = graphed(sp.detach(), zp.detach(), s_init, z_init, c, seq_mask)
                z = zout.clone()
        return s, z
