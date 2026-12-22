"""fp32 (TF32) accuracy of the fused TokenDiTProtenix block against float64 over lengths, sample counts and seeds (resumable JSONL).

    python tools/bench/token_dit_fp32_sweep.py OUT.jsonl DTYPE LENGTHS SEEDS SAMPLES [STREAMS]
    e.g. ... sweep.jsonl float32 64,128,192,256,320,384,448,512,576 0,1,2 5,16,48

One record per case: the registry measurer's own error of the cuda backend and of the pytorch reference (``foldjet_engine.measure.accuracy``,
not modified), their ratio is what ``tests/gpu/test_token_dit_len64_sm90.py`` bases its fp32 rule on. Needs an H100.
"""

from __future__ import annotations

import itertools
import json
import sys
from pathlib import Path

from foldjet_engine.measure import accuracy
from foldjet_engine.measure import config as cfgmod


def main(argv: list[str]) -> None:
    out, dtype = Path(argv[1]), argv[2]
    lengths, seeds, samples = ([int(x) for x in a.split(",")] for a in argv[3:6])
    streams = argv[6].split(",") if len(argv) > 6 else ["token_single"]
    done = set()
    if out.exists():
        for line in out.read_text().splitlines():
            r = json.loads(line)
            done.add((r["L"], r["A"], r["seed"], r["stream"], r["dtype"]))
    cfg = cfgmod.from_dict({"modules": ["TokenDiTProtenix"], "backends": ["cuda"], "device": "cuda", "seed": 0})
    for length, a, seed, stream in itertools.product(lengths, samples, seeds, streams):
        if (length, a, seed, stream, dtype) in done:
            continue
        case = cfgmod.Case(
            row=0,
            module="TokenDiTProtenix",
            model="af3",
            stream=stream,
            kwargs={"d_single": 768, "d_cond": 384, "d_pair": 128, "n_head": 16, "n": 2},
            length=length,
            depth=None,
            samples=a,
            dtype=dtype,
            mode="eval",
            seed=seed,
        )
        for r in accuracy.measure_case(case, cfg, device="cuda"):
            if r["backend"] != "cuda":
                continue
            rec = {
                "L": length, "A": a, "seed": seed, "stream": stream, "dtype": dtype, "status": r["status"],
                "err": r.get("err_backend"), "err_pt": r.get("err_pytorch"), "light": r.get("light"), "reason": r.get("reason"),
            }  # fmt: skip
            print(rec, flush=True)
            with out.open("a") as f:
                f.write(json.dumps(rec) + "\n")


if __name__ == "__main__":
    main(sys.argv)
