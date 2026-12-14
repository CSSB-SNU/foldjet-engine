"""Digest probe.jsonl: per config (module, stream, kwargs, dtype, mode) compare odd 64-multiples with neighbouring 128-multiples.
usage: python analyze.py probe.jsonl OUT.md   (CPU only)"""
import csv, json, sys, collections
from pathlib import Path

recs = {}
for line in open(sys.argv[1]):
    r = json.loads(line)
    if r["ev"] == "done" and "module" in r:
        recs[r["jk"]] = r
KERN = Path(__file__).resolve().parents[2] / "src/foldjet_engine/requirements/requirements_kernel.csv"
fam = collections.defaultdict(set)
for row in csv.DictReader(open(KERN)):
    for m in row["modules"].split("|"):
        fam[m].add(row["family"])

def pick(lst, b):
    for x in lst or []:
        if x.get("backend") == b:
            return x
    return {}

groups = collections.defaultdict(dict)
for r in recs.values():
    k = (r["module"], r["stream"], json.dumps(r["kwargs"], sort_keys=True), r["dtype"], r["mode"])
    groups[k][r["tokens"]] = r

def interp(pts, t):
    lo = [p for p in pts if p[0] < t]; hi = [p for p in pts if p[0] > t]
    if lo and hi:
        a, b = max(lo), min(hi)
        return a[1] + (b[1] - a[1]) * (t - a[0]) / (b[0] - a[0])
    return None

out, gaps, clean = [], [], collections.defaultdict(lambda: [0, 0])
for k, byt in sorted(groups.items()):
    mod, stream, kw, dt, mode = k
    ngh = {t: r for t, r in byt.items() if not r["odd"]}
    kinds = []
    ptimes, ctimes, cerr = [], [], []
    for t, r in byt.items():
        c, p = pick(r.get("speed"), "cuda"), pick(r.get("speed"), "pytorch")
        ac = pick(r.get("acc"), "cuda")
        if c.get("status") == "ok": ctimes.append((t, c["median_ms"]))
        if p.get("status") == "ok": ptimes.append((t, p["median_ms"]))
        if ac.get("status") == "measured": cerr.append((t, ac["err_backend"], ac["err_pytorch"], ac["tol"]))
    worst_neigh_err = max([e for t, e, *_ in cerr if t in ngh] or [0])
    for t in sorted(byt):
        r = byt[t]
        if not r["odd"]: continue
        c, p = pick(r.get("speed"), "cuda"), pick(r.get("speed"), "pytorch")
        ac = pick(r.get("acc"), "cuda")
        issues = []
        if r.get("timeout"): issues.append("TIMEOUT")
        if r.get("status") == "abandoned": issues.append("ABANDONED")
        if "cuda" not in [x.get("backend") for x in r.get("speed", [])]:
            issues.append("no-cuda-backend")
        else:
            if c.get("status") != "ok": issues.append(f"cuda {c.get('status')}: {c.get('reason','')[:160]}")
            if ac.get("status") not in ("measured", None) : issues.append(f"acc {ac.get('status')}: {ac.get('reason','')[:120]}")
            if ac.get("status") == "measured":
                e = ac["err_backend"]
                if ac["light"] == "RED" or (e > 1.5 * max(worst_neigh_err, 1e-9) and ac["light"] != "GREEN"):
                    issues.append(f"acc {ac['light']} err {e:.2e} (tol {ac['tol']:.2e}, neigh worst {worst_neigh_err:.2e})")
            if c.get("status") == "ok":
                exp = interp(ctimes, t) if t > 64 else None
                if exp and c["median_ms"] > 1.15 * exp: issues.append(f"cliff x{c['median_ms']/exp:.2f} of interp ({c['median_ms']:.3f} vs {exp:.3f} ms)")
                if p.get("status") == "ok":
                    sp = p["median_ms"] / c["median_ms"]
                    if sp < 1.0: issues.append(f"slower than pytorch x{sp:.2f}")
                    pe = interp([(tt, a / b) for (tt, a), (_, b) in zip(sorted(ptimes), sorted(ctimes)) if tt == _] if False else [], t)
                    nsp = [q["median_ms"] / pick(byt[tt].get("speed"), "cuda")["median_ms"] for tt in ngh for q in [pick(byt[tt].get("speed"), "pytorch")]
                           if q.get("status") == "ok" and pick(byt[tt].get("speed"), "cuda").get("status") == "ok"]
                    if t >= 192 and nsp and sp < min(nsp) / 1.3: issues.append(f"speedup {sp:.2f}x vs neighbours {min(nsp):.2f}-{max(nsp):.2f}x")
                    nxt = [x for x in ctimes if x[0] == t + 64]; pnx = [x for x in ptimes if x[0] == t + 64]
                    if t > 64 and nxt and pnx and c["median_ms"] >= 0.93 * nxt[0][1] and p["median_ms"] <= 0.85 * pnx[0][1] and c["median_ms"] >= 0.05:
                        issues.append(f"padded-to-128: cuda {c['median_ms']:.3f} ms ~ L{t+64} {nxt[0][1]:.3f} ms, pytorch {p['median_ms']:.3f} vs {pnx[0][1]:.3f}")
                if c.get("first_s", 0) > 20: issues.append(f"first call {c['first_s']} s (JIT?)")
        for f in sorted(fam.get(mod, {"?"})):
            clean[f][0] += 1
            if issues: clean[f][1] += 1
        out.append((mod, stream, kw, dt, mode, t, issues))
with open(sys.argv[2], "w") as f:
    f.write("| family | module | stream | kwargs | dtype | mode | tokens | issues |\n|---|---|---|---|---|---|---|---|\n")
    for mod, stream, kw, dt, mode, t, issues in out:
        if issues:
            f.write(f"| {','.join(sorted(fam.get(mod, {'?'})))} | {mod} | {stream} | {kw} | {dt} | {mode} | {t} | {' ; '.join(issues)} |\n")
    f.write("\nfamily: odd-length checks / with issues\n")
    for fm, (n, b) in sorted(clean.items()):
        f.write(f"{fm}: {n} / {b}\n")
print("odd records", len(out), "with issues", sum(1 for o in out if o[-1]))

# ---------------------------------------------------------------- per module/mode summary (len64-specific gaps only)
import re
summ = collections.defaultdict(lambda: collections.defaultdict(lambda: collections.defaultdict(set)))
tot = collections.defaultdict(int)
for k, byt in sorted(groups.items()):
    mod, stream, kw, dt, mode = k
    ngh = [r for t, r in byt.items() if not r["odd"]]
    n_ok = any(pick(r.get("speed"), "cuda").get("status") == "ok" for r in ngh)
    ctimes = {t: pick(r.get("speed"), "cuda") for t, r in byt.items()}
    ptimes = {t: pick(r.get("speed"), "pytorch") for t, r in byt.items()}
    worst = max([pick(r.get("acc"), "cuda").get("err_backend", 0) or 0 for r in ngh] or [0])
    for t, r in sorted(byt.items()):
        if not r["odd"]: continue
        tot[(mod, mode)] += 1
        c, p, ac = ctimes[t], ptimes[t], pick(r.get("acc"), "cuda")
        key = (mod, mode)
        if r.get("timeout") or r.get("status") == "abandoned":
            summ[key]["timeout/abandoned"][""].add(t); continue
        if "cuda" not in [x.get("backend") for x in r.get("speed", [])]:
            continue
        if c.get("status") in ("unsupported", "failed", "skipped") or ac.get("status") in ("error",):
            if c.get("status") == "skipped": summ[key]["oom-skipped (not judged)"][""].add(t); continue
            why = re.sub(r"\d+(\.\d+)?", "N", (c.get("reason") or ac.get("reason") or "")[:110])
            if n_ok: summ[key][f"{c.get('status')} at odd, served at 128-multiples"][why].add(t)
            else: summ[key]["not served at 128-multiples either (not len64-specific)"][why].add(t)
            continue
        if ac.get("status") == "measured":
            e = ac["err_backend"]
            if ac["light"] == "RED" or (e > 1.5 * max(worst, 1e-9) and ac["light"] != "GREEN"):
                summ[key]["accuracy worse than neighbours"][f"{ac['light']} err {e:.1e} vs neigh {worst:.1e}"].add(t)
        if c.get("status") == "ok" and p.get("status") == "ok":
            if p["median_ms"] / c["median_ms"] < 1.0 and all(pick(q.get("speed"), "cuda").get("status") != "ok" or pick(q.get("speed"), "pytorch").get("median_ms", 1e9) >= pick(q.get("speed"), "cuda")["median_ms"] for q in ngh): summ[key]["slower than pytorch"][f"x{p['median_ms']/c['median_ms']:.2f}"].add(t)
            nxt = ctimes.get(t + 64); pnx = ptimes.get(t + 64)
            if t > 64 and nxt and pnx and nxt.get("status") == "ok" and pnx.get("status") == "ok" and c["median_ms"] >= 0.93 * nxt["median_ms"] and p["median_ms"] <= 0.85 * pnx["median_ms"] and c["median_ms"] >= 0.05:
                summ[key]["padded to next 128 (no saving)"][""].add(t)
            pts = [(tt, x["median_ms"]) for tt, x in ctimes.items() if x.get("status") == "ok" and tt % 128 == 0]
            ex = interp(pts, t) if t > 64 else None
            if ex and c["median_ms"] > 1.15 * ex: summ[key]["cliff >1.15x interp"][f"x{c['median_ms']/ex:.2f}"].add(t)
with open(sys.argv[2].replace(".md", "_summary.md"), "w") as f:
    f.write("| module | mode | odd checks | kind | detail | odd lengths affected (token units) |\n|---|---|---|---|---|---|\n")
    for (mod, mode), kinds in sorted(summ.items()):
        for kind, d in sorted(kinds.items()):
            allts = sorted(set().union(*d.values()))
            det = "; ".join(sorted(d)[:3]) if any(d) else ""
            f.write(f"| {mod} | {mode} | {tot[(mod, mode)]} | {kind} | {det} | {','.join(map(str, allts))} |\n")
