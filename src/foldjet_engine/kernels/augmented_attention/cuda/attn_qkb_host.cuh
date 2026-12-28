// attn_qkb_host.cuh -- host side of attn_qkb.cuh (after the torch headers): ``qkb(...)`` sets the operands of this thread's next launch.
#pragma once
#if QKB
namespace {
thread_local QkbArgs qkb_cur{};
// qkvg / dqkvg [M, 4 D] bf16, rqk [M, 2 H], wq / wk [head width] fp32 (read by QKB = 2 only), part = allp [M / prpb, >= 7 D] fp32
void qkb_set(at::Tensor qkvg, at::Tensor rqk, at::Tensor wq, at::Tensor wk, at::Tensor dqkvg, at::Tensor part) {
  const int64_t M = qkvg.size(0), rows = part.size(0);
  TORCH_CHECK(rows > 0 && M % 16 == 0 && M % rows == 0, "qkb: partial rows");
  const int64_t prpb = M / rows;
  TORCH_CHECK(prpb == 2 || prpb == 4 || prpb == 8 || prpb == 16, "qkb: 2, 4, 8 or 16 token rows per partial row");
  for (auto* t : {&qkvg, &dqkvg})
    TORCH_CHECK(t->is_contiguous() && t->scalar_type() == at::kBFloat16 && t->size(0) == M && t->size(1) == 4 * DM, "qkb: qkvg / dqkvg bf16 [M, 4 D]");
  TORCH_CHECK(part.is_contiguous() && part.scalar_type() == at::kFloat && part.size(1) == 7 * DM, "qkb: partial rows fp32 [rows, 7 D]");
  if (QKB == 2) {
    TORCH_CHECK(rqk.is_contiguous() && rqk.scalar_type() == at::kFloat && rqk.numel() == M * 2 * (DM / DH), "qkb: rqk fp32 [M, 2 H]");
    for (auto* t : {&wq, &wk})
      TORCH_CHECK(t->is_contiguous() && t->scalar_type() == at::kFloat && t->numel() == DH, "qkb: norm weights fp32 [head width]");
  }
  qkb_cur = QkbArgs{static_cast<const __nv_bfloat16*>(qkvg.data_ptr()), static_cast<const float*>(rqk.data_ptr()),
                    {static_cast<const float*>(wq.data_ptr()), static_cast<const float*>(wk.data_ptr())},
                    static_cast<__nv_bfloat16*>(dqkvg.data_ptr()), static_cast<float*>(part.data_ptr()), (int)prpb};
}
}  // namespace
#define QKB_ARG , qkb_cur
#define QKB_DEF(m) m.def("qkb", &qkb_set)
#else
#define QKB_ARG
#define QKB_DEF(m)
#endif
