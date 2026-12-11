#pragma once

#include <cstdint>
#include <torch/extension.h>

enum class ProductionGemm : int64_t {
  PI05_ATTN_QKV,
  PI05_MLP_GATE_UP,
  PI05_ATTN_OUT,
  PI05_MLP_DOWN,
  GROOT_ATTN_Q_OR_OUT,
  GROOT_SELF_ATTN_KV,
  GROOT_CROSS_ATTN_KV,
  GROOT_MLP_GATE_UP,
  GROOT_MLP_DOWN,
};

torch::Tensor launch_production_gemm_cuda(
    torch::Tensor packed_activation,
    torch::Tensor packed_weight,
    torch::Tensor weight_scale,
    torch::Tensor activation_scale,
    torch::Tensor bias,
    torch::Tensor out,
    int64_t k,
    ProductionGemm preset);
