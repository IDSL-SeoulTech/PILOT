#include <climits>
#include <cstdint>

#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <torch/extension.h>

#include "cutlass/bfloat16.h"
#include "cutlass/cutlass.h"
#include "cutlass/gemm/device/gemm_universal_adapter.h"
#include "cutlass/gemm/kernel/default_gemm_universal_with_visitor.h"
#include "cutlass/epilogue/threadblock/fusion/visitors.hpp"

#include "production_gemm.h"

#define CHECK_CUDA(expr)                                                           \
  do {                                                                             \
    cudaError_t status = (expr);                                                   \
    TORCH_CHECK(status == cudaSuccess, #expr " failed: ", cudaGetErrorString(status)); \
  } while (0)

#define CHECK_CUTLASS(expr)                                                        \
  do {                                                                             \
    cutlass::Status status = (expr);                                               \
    TORCH_CHECK(status == cutlass::Status::kSuccess, #expr " failed: ", int(status)); \
  } while (0)

template <typename ThreadblockShape, typename WarpShape, int NumStages = 3>
torch::Tensor run_gemm(
    torch::Tensor packed_activation,
    torch::Tensor packed_weight,
    torch::Tensor weight_scale,
    torch::Tensor activation_scale,
    torch::Tensor bias,
    torch::Tensor out,
    int64_t k64) {
  const c10::cuda::CUDAGuard guard(packed_activation.device());
  auto stream = at::cuda::getCurrentCUDAStream();
  const int64_t m64 = packed_activation.size(0);
  const int64_t n64 = packed_weight.size(0);
  const int64_t packed_k64 = packed_activation.size(1);
  TORCH_CHECK(m64 > 0 && n64 > 0 && k64 > 0, "empty dimensions are unsupported");
  TORCH_CHECK(packed_k64 == k64 / 2, "activation packed K mismatch");
  TORCH_CHECK(packed_weight.size(1) == packed_k64, "weight packed K mismatch");
  TORCH_CHECK(weight_scale.numel() == n64, "weight scale mismatch");
  TORCH_CHECK(activation_scale.numel() == m64, "activation scale mismatch");
  TORCH_CHECK(bias.numel() == 0 || bias.numel() == n64, "bias mismatch");
  TORCH_CHECK(out.scalar_type() == torch::kBFloat16, "only BF16 output is supported");
  TORCH_CHECK(out.size(0) == m64 && out.size(1) == n64, "output shape mismatch");
  TORCH_CHECK(k64 % 64 == 0, "K must be divisible by 64");
  TORCH_CHECK(m64 <= INT_MAX && n64 <= INT_MAX && k64 <= INT_MAX, "shape exceeds int range");
  const int m = static_cast<int>(m64);
  const int n = static_cast<int>(n64);
  const int k = static_cast<int>(k64);

  using ElementA = cutlass::int4b_t;
  using ElementB = cutlass::int4b_t;
  using ElementC = cutlass::bfloat16_t;
  using ElementCompute = float;
  using ElementAccumulator = int32_t;
  using LayoutA = cutlass::layout::RowMajor;
  using LayoutB = cutlass::layout::ColumnMajor;
  using LayoutC = cutlass::layout::RowMajor;
  using InstructionShape = cutlass::gemm::GemmShape<16, 8, 64>;
  constexpr int AlignmentA = 32;
  constexpr int AlignmentB = 32;
  constexpr int AlignmentC = 8;
  constexpr int EpilogueStages = 1;

  using namespace cute;
  using OutputTileThreadMap = cutlass::epilogue::threadblock::OutputTileThreadLayout<
      ThreadblockShape, WarpShape, ElementC, AlignmentC, EpilogueStages>;
  using Accum = cutlass::epilogue::threadblock::VisitorAccFetch;
  using ActScale = cutlass::epilogue::threadblock::VisitorColBroadcast<
      OutputTileThreadMap, ElementCompute, cute::Stride<_1, _0, int32_t>>;
  using WeightScale = cutlass::epilogue::threadblock::VisitorRowBroadcast<
      OutputTileThreadMap, ElementCompute, cute::Stride<_0, _1, int32_t>>;
  using Bias = cutlass::epilogue::threadblock::VisitorRowBroadcast<
      OutputTileThreadMap, ElementCompute, cute::Stride<_0, _1, int32_t>>;
  using Mul0 = cutlass::epilogue::threadblock::VisitorCompute<
      cutlass::multiplies, ElementCompute, ElementCompute,
      cutlass::FloatRoundStyle::round_to_nearest>;
  using EVTMul0 = cutlass::epilogue::threadblock::Sm80EVT<Mul0, Accum, ActScale>;
  using Mul1 = cutlass::epilogue::threadblock::VisitorCompute<
      cutlass::multiplies, ElementCompute, ElementCompute,
      cutlass::FloatRoundStyle::round_to_nearest>;
  using EVTMul1 = cutlass::epilogue::threadblock::Sm80EVT<Mul1, EVTMul0, WeightScale>;
  using AddBias = cutlass::epilogue::threadblock::VisitorCompute<
      cutlass::plus, ElementC, ElementCompute,
      cutlass::FloatRoundStyle::round_to_nearest>;
  using EVTAddBias = cutlass::epilogue::threadblock::Sm80EVT<AddBias, EVTMul1, Bias>;
  using D = cutlass::epilogue::threadblock::VisitorAuxStore<
      OutputTileThreadMap, ElementC, cutlass::FloatRoundStyle::round_to_nearest,
      cute::Stride<int64_t, _1, int64_t>>;
  using EVTD = cutlass::epilogue::threadblock::Sm80EVT<D, EVTAddBias>;
  using EVTKernel = typename cutlass::gemm::kernel::DefaultGemmWithVisitor<
      ElementA, LayoutA, cutlass::ComplexTransform::kNone, AlignmentA,
      ElementB, LayoutB, cutlass::ComplexTransform::kNone, AlignmentB,
      ElementC, LayoutC, AlignmentC,
      ElementAccumulator, ElementCompute,
      cutlass::arch::OpClassTensorOp, cutlass::arch::Sm80,
      ThreadblockShape, WarpShape, InstructionShape, EVTD,
      cutlass::gemm::threadblock::GemmIdentityThreadblockSwizzle<>, NumStages,
      cutlass::arch::OpMultiplyAddSaturate, EpilogueStages>::GemmKernel;
  using DeviceGemm = cutlass::gemm::device::GemmUniversalAdapter<EVTKernel>;

  auto* out_ptr = reinterpret_cast<ElementC*>(out.data_ptr<at::BFloat16>());
  typename EVTD::Arguments callback_args{
    {
      {
        {
          {},
          {activation_scale.data_ptr<float>(), ElementCompute(1), {_1{}, _0{}, int32_t(m)}},
          {}
        },
        {weight_scale.data_ptr<float>(), ElementCompute(1), {_0{}, _1{}, int32_t(n)}},
        {}
      },
      {bias.numel() ? bias.data_ptr<float>() : nullptr, ElementCompute(0),
       {_0{}, _1{}, int32_t(n)}},
      {}
    },
    {out_ptr, {int64_t(n), _1{}, int64_t(m) * int64_t(n)}}
  };
  typename DeviceGemm::Arguments arguments(
      cutlass::gemm::GemmUniversalMode::kGemm,
      cutlass::gemm::GemmCoord(m, n, k), 1, callback_args,
      reinterpret_cast<ElementA*>(packed_activation.data_ptr<uint8_t>()),
      reinterpret_cast<ElementB*>(packed_weight.data_ptr<uint8_t>()),
      nullptr, nullptr,
      int64_t(m) * int64_t(k), int64_t(n) * int64_t(k), 0, 0,
      k, k, 0, 0, nullptr, nullptr, nullptr);

  const size_t workspace_size = DeviceGemm::get_workspace_size(arguments);
  torch::Tensor workspace;
  uint8_t* workspace_ptr = nullptr;
  if (workspace_size) {
    workspace = torch::empty(
        {static_cast<int64_t>(workspace_size)},
        packed_activation.options().dtype(torch::kUInt8));
    workspace_ptr = workspace.data_ptr<uint8_t>();
  }
  DeviceGemm op;
  CHECK_CUTLASS(op.initialize(arguments, workspace_ptr, stream));
  CHECK_CUTLASS(op(stream));
  CHECK_CUDA(cudaGetLastError());
  return out;
}

torch::Tensor launch_production_gemm_cuda(
    torch::Tensor packed_activation,
    torch::Tensor packed_weight,
    torch::Tensor weight_scale,
    torch::Tensor activation_scale,
    torch::Tensor bias,
    torch::Tensor out,
    int64_t k,
    ProductionGemm preset) {
  switch (preset) {
    case ProductionGemm::PI05_ATTN_QKV:
      return run_gemm<
          cutlass::gemm::GemmShape<32, 64, 128>,
          cutlass::gemm::GemmShape<16, 32, 128>, 4>(
          packed_activation, packed_weight, weight_scale, activation_scale,
          bias, out, k);
    case ProductionGemm::PI05_MLP_GATE_UP:
      return run_gemm<
          cutlass::gemm::GemmShape<32, 64, 128>,
          cutlass::gemm::GemmShape<16, 32, 128>, 4>(
          packed_activation, packed_weight, weight_scale, activation_scale,
          bias, out, k);
    case ProductionGemm::PI05_ATTN_OUT:
      return run_gemm<
          cutlass::gemm::GemmShape<32, 32, 256>,
          cutlass::gemm::GemmShape<16, 32, 256>>(
          packed_activation, packed_weight, weight_scale, activation_scale,
          bias, out, k);
    case ProductionGemm::PI05_MLP_DOWN:
      return run_gemm<
          cutlass::gemm::GemmShape<32, 32, 256>,
          cutlass::gemm::GemmShape<16, 32, 256>>(
          packed_activation, packed_weight, weight_scale, activation_scale,
          bias, out, k);
    case ProductionGemm::GROOT_ATTN_Q_OR_OUT:
      return run_gemm<
          cutlass::gemm::GemmShape<32, 32, 128>,
          cutlass::gemm::GemmShape<16, 32, 128>, 4>(
          packed_activation, packed_weight, weight_scale, activation_scale,
          bias, out, k);
    case ProductionGemm::GROOT_SELF_ATTN_KV:
      return run_gemm<
          cutlass::gemm::GemmShape<32, 64, 256>,
          cutlass::gemm::GemmShape<16, 32, 256>>(
          packed_activation, packed_weight, weight_scale, activation_scale,
          bias, out, k);
    case ProductionGemm::GROOT_CROSS_ATTN_KV:
      return run_gemm<
          cutlass::gemm::GemmShape<32, 64, 256>,
          cutlass::gemm::GemmShape<16, 32, 256>>(
          packed_activation, packed_weight, weight_scale, activation_scale,
          bias, out, k);
    case ProductionGemm::GROOT_MLP_GATE_UP:
      return run_gemm<
          cutlass::gemm::GemmShape<32, 64, 128>,
          cutlass::gemm::GemmShape<16, 32, 128>, 4>(
          packed_activation, packed_weight, weight_scale, activation_scale,
          bias, out, k);
    case ProductionGemm::GROOT_MLP_DOWN:
      return run_gemm<
          cutlass::gemm::GemmShape<32, 32, 256>,
          cutlass::gemm::GemmShape<16, 32, 256>>(
          packed_activation, packed_weight, weight_scale, activation_scale,
          bias, out, k);
  }
  TORCH_CHECK(false, "unsupported PILOT production GEMM preset");
}
