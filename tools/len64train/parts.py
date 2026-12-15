"""kernel durations (torch.profiler) and warm CUDA-graph time of the TriangleAttention train step.  usage: python parts.py d_pair n_head L..."""
import sys, time, collections, re, torch
from foldjet_engine.measure import speed as S
from foldjet_engine.modules.triangle import TriangleAttention

dp, nh = int(sys.argv[1]), int(sys.argv[2])
dev = torch.device("cuda")
for L in map(int, sys.argv[3:]):
    torch.manual_seed(0)
    m = TriangleAttention(dp, nh, master_weights=True, backend="cuda", p_drop=0.25).cuda().train()
    x = torch.randn(1, L, L, dp, device=dev).bfloat16().requires_grad_()
    mask = torch.ones(1, L, dtype=torch.bool, device=dev)
    mask[:, L - L // 8:] = False

    def step():
        for p in [x, *m.parameters()]:
            p.grad = None
        with torch.autocast("cuda", torch.bfloat16):
            y = m(x, mask=mask)
        y.backward(torch.ones_like(y))

    for _ in range(3):
        step()
    torch.cuda.synchronize()
    with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CUDA, torch.profiler.ProfilerActivity.CPU]) as prof:
        for _ in range(5):
            step()
        torch.cuda.synchronize()
    tot = collections.Counter()
    for e in prof.events():
        if e.device_type == torch.autograd.DeviceType.CUDA:
            name = re.sub(r"<.*", "", e.name.replace("(anonymous namespace)::", "").replace("void ", "")).split("(")[0]
            tot[name[:60]] += e.time_range.elapsed_us() / 5
    print(f"L={L} total kernel {sum(tot.values()):.1f} us: " + " | ".join(f"{k} {v:.1f}" for k, v in tot.most_common(12)), flush=True)
