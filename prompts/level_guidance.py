"""Shared seed and algorithm-analysis strategies for each KernelBench level."""

FORWARD_CONTRACT = """The external evaluator checks accuracy. Compute every forward from the current input.
Never run a reference forward to validate or calibrate a fast path inside the model.
Never cache input-dependent results, validation flags or dispatch decisions across calls,
including by tensor identity or version. Weight-only packing is allowed with invalidation
on parameter changes. Preserve shape, dtype and device guards for supported paths.

"""

TRITON_RULES = """Use @triton.jit for device kernels. Use up to three grid axes and ceiling division
for partial tiles. Use constexpr power-of-two extents for tl.arange(0, BLOCK).
Derive offsets and broadcastable masks from each operand's shape and strides.
Mask tails with the identity appropriate to the reduction. Use numerically stable
activations and the exact approximation mode from the reference.
"""

LEVEL_GUIDANCE = {
    "single": """Single-operator strategies. Choose by shape, strides and available parallelism.
- Matrix multiplication: if a long K leaves too few output tiles, consider split-K and count its merge cost.
- Convolution: compare direct tiles with implicit GEMM including packing costs. For strided transposed convolution, group outputs by contributing filter offsets.
- Reduction: map loads to the actual reduction axis; compare one program per row with a partial reduction plus merge.""",
    "fusion": """Fusion strategies. Follow the producer and consumer in the reference and choose a strategy that fits.
- Convolution followed by pooling or reduction: accumulate window extrema or partial sums in the producer tile. Account for halos, stride and intervening operations; for transposed convolution consider grouping output positions by phase.
- Convolution followed by normalization and reduction: accumulate channel or group sums and squares during convolution. Combine them with the live affine parameters where the downstream reduction permits; preserve training statistics and nonlinearities.
- GEMM followed by pointwise operations or a row reduction: apply the pointwise work in the output tile, then combine partial reductions in the required order. For softmax or logsumexp, merge using stable maxima and sums. Compare against a library GEMM plus a fused epilogue.""",
    "network": """Network strategies. Identify repeated work at the actual shape and trace dependencies to the returned outputs.
- Recurrent networks: consider batching input projections across time and reusing recurrent state across steps.
- Transformers: derive token count and batch/sequence axes. For short sequences, compare a fused encoder block with separate attention, projection and normalization launches.
- Repeated convolution or linear blocks: consider reusing intermediate buffers and writing branch outputs into destination slices. Include packing costs and preserve activations between layers.""",
}
