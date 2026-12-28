"""cuBLASLt GEMMs of the H100 token DiT without the 4-byte memset node (``cfp-b6``; bf16, f32 accumulate, same operands, same bits).

cuBLAS' persistent ``nvjet_*_coop*`` kernels (the heuristic's first choice for M >= ~1500 rows at N 768 / 3072) zero a 4-byte tile
counter with a ``cudaMemsetAsync`` before every launch. In a CUDA graph that is a memset node of 0.8 us that costs 2-6 us of idle
(node launch latency, no overlap with the previous kernel's tail): 5.5-6.6 us before every q|k|v|g GEMM of a dit_eval block, ~46 us per
dit_train step. cuBLASLt returns several algorithms for the same problem; some run the same product as one kernel with no counter.

:class:`Selector` finds, once per (shape, strides, alignment, dtype, bias) outside any capture, the first algorithm of the heuristic's
top ``N_REQ`` that (a) captures as exactly one kernel node and no memset, (b) returns bit-identical results to the caller's own cuBLAS
line (``ref``) on the real operands and (c) is >= 1 % faster than it in a flushed-L2 graph replay. No such algorithm (or a call inside a
capture with a cold cache): ``ref()`` runs, unchanged. The probe reads the operands only; it writes scratch buffers.

If the extension does not build or load, that is tried once per process: one warning, then every GEMM runs its own cuBLAS line (:func:`_ext_or_none`).

Products of at least ``FAST_ROWS`` rows (bf16 output) take the fastest bit-identical candidate instead, memset or not (:meth:`Selector._fastest`).

Switch ``FOLDJET_ENGINE_TOKEN_H100_LT_NOMEMSET`` (default on); ``0`` = every GEMM runs its own cuBLAS line.
"""

from __future__ import annotations

import functools
import os
import warnings
from pathlib import Path

import torch

N_REQ = int(os.environ.get("FOLDJET_ENGINE_TOKEN_H100_LT_NREQ", "8"))
ENABLED = os.environ.get("FOLDJET_ENGINE_TOKEN_H100_LT_NOMEMSET", "1") != "0"
#: bf16 products with at least this many rows take the fastest bit-identical candidate, with or without the counter memset (0: off)
FAST_ROWS = int(os.environ.get("FOLDJET_ENGINE_TOKEN_H100_LT_FAST_ROWS", "6144"))

_CPP = r"""#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <cublasLt.h>
#include <map>
#include <mutex>
#include <tuple>
#include <vector>
// out[M,N] = a[M,K] @ b[K,N] (+ bias), operands as dense row- or column-major views (the layout of train.py's owned_addmm)
namespace {
void ck(cublasStatus_t s){TORCH_CHECK(s==CUBLAS_STATUS_SUCCESS,"Lt-nomemset status ",int(s));}
struct Desc {
 cublasLtMatmulDesc_t op=nullptr;cublasLtMatrixLayout_t x=nullptr,y=nullptr,o=nullptr;cublasLtMatmulPreference_t pref=nullptr;
 ~Desc(){if(pref)cublasLtMatmulPreferenceDestroy(pref);if(o)cublasLtMatrixLayoutDestroy(o);if(y)cublasLtMatrixLayoutDestroy(y);if(x)cublasLtMatrixLayoutDestroy(x);if(op)cublasLtMatmulDescDestroy(op);}
};
void build(Desc& d,const at::Tensor& a,const at::Tensor& b,const at::Tensor& bias,bool hb,bool f32o,const at::Tensor& out,size_t bytes){
 const auto dtype=CUDA_R_16BF;const auto odt=f32o?CUDA_R_32F:CUDA_R_16BF;
 ck(cublasLtMatmulDescCreate(&d.op,CUBLAS_COMPUTE_32F,CUDA_R_32F));
 auto layout=[&](const at::Tensor& t,cudaDataType dt,cublasLtMatrixLayout_t* p){
  bool row=t.stride(1)==1;
  TORCH_CHECK(row?t.stride(0)>=t.size(1):(t.stride(0)==1&&t.stride(1)>=t.size(0)),"Lt-nomemset dense matrix");
  ck(cublasLtMatrixLayoutCreate(p,dt,row?t.size(1):t.size(0),row?t.size(0):t.size(1),row?t.stride(0):t.stride(1)));
 };
 layout(b,dtype,&d.x);layout(a,dtype,&d.y);layout(out,odt,&d.o);
 cublasOperation_t tx=b.stride(1)==1?CUBLAS_OP_N:CUBLAS_OP_T,ty=a.stride(1)==1?CUBLAS_OP_N:CUBLAS_OP_T;
 ck(cublasLtMatmulDescSetAttribute(d.op,CUBLASLT_MATMUL_DESC_TRANSA,&tx,sizeof(tx)));
 ck(cublasLtMatmulDescSetAttribute(d.op,CUBLASLT_MATMUL_DESC_TRANSB,&ty,sizeof(ty)));
 if(hb){cublasLtEpilogue_t e=CUBLASLT_EPILOGUE_BIAS;const void* bp=bias.data_ptr();
  ck(cublasLtMatmulDescSetAttribute(d.op,CUBLASLT_MATMUL_DESC_EPILOGUE,&e,sizeof(e)));
  ck(cublasLtMatmulDescSetAttribute(d.op,CUBLASLT_MATMUL_DESC_BIAS_POINTER,&bp,sizeof(bp)));
  ck(cublasLtMatmulDescSetAttribute(d.op,CUBLASLT_MATMUL_DESC_BIAS_DATA_TYPE,&dtype,sizeof(dtype)));}
 ck(cublasLtMatmulPreferenceCreate(&d.pref));
 ck(cublasLtMatmulPreferenceSetAttribute(d.pref,CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES,&bytes,sizeof(bytes)));
 const void* ptrs[]={b.data_ptr(),a.data_ptr(),out.data_ptr(),out.data_ptr()};
 cublasLtMatmulPreferenceAttributes_t at[]={CUBLASLT_MATMUL_PREF_MIN_ALIGNMENT_A_BYTES,CUBLASLT_MATMUL_PREF_MIN_ALIGNMENT_B_BYTES,CUBLASLT_MATMUL_PREF_MIN_ALIGNMENT_C_BYTES,CUBLASLT_MATMUL_PREF_MIN_ALIGNMENT_D_BYTES};
 for(int i=0;i<4;++i){uint32_t al=256;while(reinterpret_cast<uintptr_t>(ptrs[i])%al)al>>=1;ck(cublasLtMatmulPreferenceSetAttribute(d.pref,at[i],&al,sizeof(al)));}
}
std::vector<cublasLtMatmulHeuristicResult_t> heuristics(const at::Tensor& a,const at::Tensor& b,const at::Tensor& bias,bool hb,bool f32o,const at::Tensor& out,int n,size_t bytes){
 Desc d;build(d,a,b,bias,hb,f32o,out,bytes);
 std::vector<cublasLtMatmulHeuristicResult_t> r(n);int found=0;
 ck(cublasLtMatmulAlgoGetHeuristic(at::cuda::getCurrentCUDABlasLtHandle(),d.op,d.x,d.y,d.o,d.o,d.pref,n,r.data(),&found));
 r.resize(found);return r;
}
}
// the algorithms the heuristic returns for this problem (count)
int64_t lt_count(at::Tensor a,at::Tensor b,at::Tensor bias,bool hb,bool f32o,int64_t n,c10::optional<at::Tensor> into){
 c10::cuda::CUDAGuard g(a.device());
 auto out=into?*into:torch::empty({a.size(0),b.size(1)},a.options().dtype(f32o?at::kFloat:at::kBFloat16));
 return (int64_t)heuristics(a,b,bias,hb,f32o,out,int(n),at::cuda::getCUDABlasLtWorkspaceSize()).size();
}
// into: write there (a dense or row-strided view of the output shape and dtype) instead of a new tensor
at::Tensor lt_mm(at::Tensor a,at::Tensor b,at::Tensor bias,bool hb,bool f32o,int64_t idx,int64_t n,c10::optional<at::Tensor> into){
 c10::cuda::CUDAGuard g(a.device());
 if(into)TORCH_CHECK(into->dim()==2&&into->size(0)==a.size(0)&&into->size(1)==b.size(1)&&into->is_cuda()&&into->scalar_type()==(f32o?at::kFloat:at::kBFloat16),"Lt-nomemset output");
 const size_t bytes=at::cuda::getCUDABlasLtWorkspaceSize();
 auto out=into?*into:torch::empty({a.size(0),b.size(1)},a.options().dtype(f32o?at::kFloat:at::kBFloat16));
 auto r=heuristics(a,b,bias,hb,f32o,out,int(n),bytes);
 TORCH_CHECK(idx>=0&&idx<(int64_t)r.size(),"Lt-nomemset algorithm index");
 auto ws=torch::empty({int64_t(bytes)},a.options().dtype(at::kByte));
 Desc d;build(d,a,b,bias,hb,f32o,out,bytes);
 float alpha=1,beta=0;
 ck(cublasLtMatmul(at::cuda::getCurrentCUDABlasLtHandle(),d.op,&alpha,b.data_ptr(),d.x,a.data_ptr(),d.y,&beta,out.data_ptr(),d.o,out.data_ptr(),d.o,&r[idx].algo,ws.data_ptr(),bytes,at::cuda::getCurrentCUDAStream()));
 return out;
}
// node counts of a kept graph: [kernel, memcpy, memset, host, graph, empty, ...]
std::vector<int64_t> lt_graph_nodes(int64_t gptr){
 cudaGraph_t g=(cudaGraph_t)gptr;size_t n=0;cudaGraphGetNodes(g,nullptr,&n);std::vector<cudaGraphNode_t> nodes(n);cudaGraphGetNodes(g,nodes.data(),&n);
 std::vector<int64_t> cnt(16,0);for(size_t i=0;i<n;++i){cudaGraphNodeType t;cudaGraphNodeGetType(nodes[i],&t);if((int)t<16)cnt[(int)t]++;}
 return cnt;
}
"""


@functools.lru_cache(maxsize=1)
def ext():
    from foldjet_engine.kernels._codegraph import CUDA_HOME_STANDIN
    from foldjet_engine.kernels._nvcc import ensure_cuda_home, load_inline_extension

    cuda_home = ensure_cuda_home() or CUDA_HOME_STANDIN
    return load_inline_extension(
        name="token_h100_lt_nomemset",
        cpp_sources=_CPP,
        functions=["lt_count", "lt_mm", "lt_graph_nodes"],
        with_cuda=True,
        extra_include_paths=[str(Path(cuda_home) / "targets" / "x86_64-linux" / "include")],
        extra_cflags=["-O3"],
        extra_ldflags=["-lcublas", "-lcublasLt"],
        verbose=False,
    )


@functools.lru_cache(maxsize=1)
def _ext_or_none():
    """:func:`ext`, or None when it does not build or load: tried once per process (``lru_cache`` keeps no exception, so ``ext`` itself would
    start the failed build again at every new GEMM shape), one warning. Optional by design: the caller's cuBLAS line gives the same bits."""
    try:
        return ext()
    except Exception as exc:
        warnings.warn(
            "foldjet_engine: the token_h100_lt_nomemset extension failed to build or load; the H100 token DiT GEMMs run on plain cuBLAS "
            f"in this process (same results, a few us slower per block): {type(exc).__name__}: {str(exc)[-600:]}",
            RuntimeWarning,
            stacklevel=2,
        )
        return None


def _align(t: torch.Tensor) -> int:
    p, a = t.data_ptr(), 256
    while p % a:
        a >>= 1
    return a


def _capturing() -> bool:
    return torch.cuda.is_current_stream_capturing()


class Selector:
    """One per device: ``mm(a, b, bias, ref, fp32_out)`` = ``ref()`` or the same product through a memset-free algorithm."""

    def __init__(self, device):
        self.device = torch.device(device)
        self.cache: dict[tuple, int] = {}
        self._flush = None
        self.log: list[tuple] = []  # (idx, t_ref_us, t_alg_us) of every probe (tests, tools)
        self.errors: list[str] = []

    # -- probe -------------------------------------------------------------------------------------------------------------------
    def _graph(self, fn):
        s = torch.cuda.Stream(self.device)
        # Streams come round robin from a pool of 32. A workspace cuBLAS took on the capture stream before the capture does not belong to
        # the graph: once it is freed, the graph's memset node points nowhere (invalid argument, or a launch failure).
        if s == torch.cuda.graph.default_capture_stream:
            s = torch.cuda.Stream(self.device)
        s.wait_stream(torch.cuda.current_stream(self.device))
        with torch.cuda.stream(s):
            fn()  # warm: cuBLAS init and workspace
        torch.cuda.current_stream(self.device).wait_stream(s)
        torch.cuda.synchronize(self.device)
        g = torch.cuda.CUDAGraph(keep_graph=True)
        with torch.cuda.graph(g):
            for _ in range(4):
                fn()
        return g

    def _time(self, g) -> float:
        if self._flush is None:
            self._flush = torch.empty(128 << 20, dtype=torch.uint8, device=self.device)
        ts = []
        for _ in range(7):
            self._flush.zero_()
            a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            a.record()
            g.replay()
            b.record()
            torch.cuda.synchronize(self.device)
            ts.append(a.elapsed_time(b) * 250.0)  # us per call (4 per graph)
        ts.sort()
        return ts[len(ts) // 2]

    def _probe(self, a, b, bias, ref, f32o, out=None) -> int:
        e = _ext_or_none()
        if e is None:
            return -1
        hb = bias is not None
        bz = bias if hb else a
        gref = self._graph(ref)
        nref = e.lt_graph_nodes(gref.raw_cuda_graph())
        self.errors.append(f"nodes ref {nref}")
        if FAST_ROWS and not f32o and a.shape[0] >= FAST_ROWS:
            return self._fastest(e, a, b, bz, hb, ref, gref, out)
        if nref[2] == 0:  # the reference runs without a memset node: nothing to remove
            return -1
        base = ref().clone()
        tref = self._time(gref)
        n = e.lt_count(a, b, bz, hb, f32o, N_REQ, out)
        for i in range(n):
            try:
                g = self._graph(lambda i=i: e.lt_mm(a, b, bz, hb, f32o, i, N_REQ, out))
                nn = e.lt_graph_nodes(g.raw_cuda_graph())
                self.errors.append(f"cand {i} nodes {nn[:4]}")
                if nn[0] != 4 or nn[2] != 0 or sum(nn) != 4:  # 4 calls per graph: kernels only
                    continue
                o = e.lt_mm(a, b, bz, hb, f32o, i, N_REQ, out)
                self.errors.append(f"cand {i} equal {bool(torch.equal(o, base))}")
                if o.dtype != base.dtype or not torch.equal(o, base):
                    continue
                t = self._time(g)
            except Exception as exc:
                self.errors.append(f"cand {i}: {exc!r}"[:200])
                continue
            self.log.append((i, tref, t))
            if t <= 0.99 * tref:
                return i
            return -1  # the first memset-free, bit-identical algorithm is not faster: keep the reference
        return -1

    def _fastest(self, e, a, b, bz, hb, ref, gref, out=None) -> int:
        """Large products (the training block: M = samples x tokens): the heuristic orders its algorithms by a model, and at M 24576 its first
        choice is up to 15 % slower than a later one of the same bits. Every one-kernel candidate that returns the reference's bits is timed;
        the best is timed again, alternating with the reference, and taken when it is >= 2 % faster."""
        base, best = ref().clone(), None  # (clone: with ``out`` every candidate writes the same tensor)
        for i in range(e.lt_count(a, b, bz, hb, False, N_REQ, out)):
            try:
                if not torch.equal(e.lt_mm(a, b, bz, hb, False, i, N_REQ, out), base):
                    continue
                g = self._graph(lambda i=i: e.lt_mm(a, b, bz, hb, False, i, N_REQ, out))
                nn = e.lt_graph_nodes(g.raw_cuda_graph())
                if nn[0] != 4 or sum(nn) != 4 + nn[2]:  # one kernel a call, at most its counter memset beside it
                    continue
                t = self._time(g)
            except Exception as exc:
                self.errors.append(f"cand {i}: {exc!r}"[:200])
                continue
            if best is None or t < best[0]:
                best = (t, i, g)
        if best is None:
            return -1
        pairs = [(self._time(gref), self._time(best[2])) for _ in range(3)]
        tref, t = sorted(p[0] for p in pairs)[1], sorted(p[1] for p in pairs)[1]
        self.log.append((best[1], tref, t))
        return best[1] if t <= 0.98 * tref else -1

    # -- call --------------------------------------------------------------------------------------------------------------------
    def mm(self, a, b, bias, ref, fp32_out=False, out=None):
        """``out``: the tensor ``ref`` writes and returns; the chosen algorithm writes it too (its row stride is part of the problem)."""
        if not ENABLED:
            return ref()
        key = (tuple(a.shape), tuple(a.stride()), tuple(b.shape), tuple(b.stride()), bias is not None, fp32_out, _align(a), _align(b))
        if out is not None:
            key += (tuple(out.stride()), _align(out))
        idx = self.cache.get(key)
        if idx is None:
            if _capturing():
                return ref()
            try:
                idx = self._probe(a, b, bias, ref, fp32_out, out)
            except Exception as exc:
                self.errors.append(f"probe: {exc!r}"[:300])
                idx = -1
            self.cache[key] = idx
        if idx < 0:
            return ref()
        e = ext()  # built: the probe that chose idx used it
        return e.lt_mm(a, b, bias if bias is not None else a, bias is not None, fp32_out, idx, N_REQ, out)


@functools.lru_cache(maxsize=8)
def for_device(index: int) -> Selector:
    return Selector(torch.device("cuda", index))


def for_call(single: torch.Tensor, *, fp32: bool, b200: bool) -> Selector | None:
    """The selector for one H100 bf16 token DiT call, or None (other cards / dtypes / switch off: the caller's cuBLAS lines run unchanged)."""
    if not ENABLED or fp32 or b200 or single.dtype is not torch.bfloat16 or not single.is_cuda:
        return None
    if torch.compiler.is_compiling() or torch.cuda.get_device_capability(single.device) != (9, 0):
        return None
    return for_device(single.device.index if single.device.index is not None else torch.cuda.current_device())


def for_device_h100(device) -> Selector | None:
    """The selector for a call whose operand dtype the caller checks per product (training closures), or None off H100 / switched off."""
    device = torch.device(device)
    if not ENABLED or device.type != "cuda" or torch.compiler.is_compiling() or torch.cuda.get_device_capability(device) != (9, 0):
        return None
    return for_device(device.index if device.index is not None else torch.cuda.current_device())
