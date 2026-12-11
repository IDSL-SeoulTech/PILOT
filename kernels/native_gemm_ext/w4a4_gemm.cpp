#include <torch/extension.h>

#include "production_gemm.h"

#define DEFINE_PRODUCTION_GEMM(function_name, preset_name)                       \
  torch::Tensor function_name(                                                   \
      torch::Tensor packed_activation,                                           \
      torch::Tensor packed_weight,                                               \
      torch::Tensor weight_scale,                                                \
      torch::Tensor activation_scale,                                            \
      torch::Tensor bias,                                                        \
      torch::Tensor out,                                                         \
      int64_t k) {                                                               \
    return launch_production_gemm_cuda(                                          \
        packed_activation, packed_weight, weight_scale, activation_scale,        \
        bias, out, k, ProductionGemm::preset_name);                              \
  }

DEFINE_PRODUCTION_GEMM(pi05_attn_qkv, PI05_ATTN_QKV)
DEFINE_PRODUCTION_GEMM(pi05_mlp_gate_up, PI05_MLP_GATE_UP)
DEFINE_PRODUCTION_GEMM(pi05_attn_out, PI05_ATTN_OUT)
DEFINE_PRODUCTION_GEMM(pi05_mlp_down, PI05_MLP_DOWN)
DEFINE_PRODUCTION_GEMM(groot_attn_q_or_out, GROOT_ATTN_Q_OR_OUT)
DEFINE_PRODUCTION_GEMM(groot_self_attn_kv, GROOT_SELF_ATTN_KV)
DEFINE_PRODUCTION_GEMM(groot_cross_attn_kv, GROOT_CROSS_ATTN_KV)
DEFINE_PRODUCTION_GEMM(groot_mlp_gate_up, GROOT_MLP_GATE_UP)
DEFINE_PRODUCTION_GEMM(groot_mlp_down, GROOT_MLP_DOWN)

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("pi05_attn_qkv", &pi05_attn_qkv,
        "PILOT pi0.5 grouped attention QKV W4A4 GEMM");
  m.def("pi05_mlp_gate_up", &pi05_mlp_gate_up,
        "PILOT pi0.5 grouped MLP gate/up W4A4 GEMM");
  m.def("pi05_attn_out", &pi05_attn_out,
        "PILOT pi0.5 attention output W4A4 GEMM");
  m.def("pi05_mlp_down", &pi05_mlp_down,
        "PILOT pi0.5 MLP down W4A4 GEMM");
  m.def("groot_attn_q_or_out", &groot_attn_q_or_out,
        "PILOT GR00T attention Q/output W4A4 GEMM");
  m.def("groot_self_attn_kv", &groot_self_attn_kv,
        "PILOT GR00T grouped self-attention KV W4A4 GEMM");
  m.def("groot_cross_attn_kv", &groot_cross_attn_kv,
        "PILOT GR00T grouped cross-attention KV W4A4 GEMM");
  m.def("groot_mlp_gate_up", &groot_mlp_gate_up,
        "PILOT GR00T MLP gate/up W4A4 GEMM");
  m.def("groot_mlp_down", &groot_mlp_down,
        "PILOT GR00T MLP down W4A4 GEMM");
}

#undef DEFINE_PRODUCTION_GEMM
