#pragma once

#include <c10/util/Optional.h>
#include <cuda_runtime.h>
#include <torch/extension.h>

#include <cstdint>

namespace duort {

void launch_fused_rmsnorm(
    const torch::Tensor& x,
    const torch::Tensor& weight,
    torch::Tensor& out,
    float eps,
    bool unit_offset,
    cudaStream_t stream);

void launch_fused_ada_rmsnorm(
    const torch::Tensor& x,
    const torch::Tensor& mod,
    const c10::optional<torch::Tensor>& weight,
    torch::Tensor& out,
    float eps,
    int32_t scale_offset,
    int32_t shift_offset,
    cudaStream_t stream);

void launch_fused_rope_cos_sin(
    const torch::Tensor& x,
    const torch::Tensor& cos,
    const torch::Tensor& sin,
    torch::Tensor& out,
    cudaStream_t stream);

void launch_fused_suffix_attn_lse_merge(
    const torch::Tensor& q,
    const torch::Tensor& k_suf,
    const torch::Tensor& v_suf,
    const torch::Tensor& out_pre,
    const torch::Tensor& lse_pre,
    torch::Tensor& out,
    int32_t mask_mode,
    cudaStream_t stream);

}  // namespace duort
