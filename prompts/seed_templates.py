"""Optional implementation sketches selected from the reference model."""
import ast
from pathlib import Path

CONV = """Implicit GEMM convolution:
  for group, spatial_tile, output_channel_tile in parallel:
      acc = 0
      for tap, input_channel_tile in group:
          patch = masked_load(output_pos * stride - padding + tap * dilation)
          acc += dot(patch, packed_filter[group, tap, input_channel_tile, output_channel_tile])
      apply_bias_and_store(acc)
Gather patches on demand. Compare channel-last packing cost with spatial reuse in native layout.
For depthwise or tiny groups, direct spatial tiles may use the hardware better."""

TRANSPOSE = """Transposed convolution by output phase:
  for group, phase, output_tile in parallel:
      acc = 0
      for tap with (phase + padding - tap * dilation) divisible by stride:
          index = (output_pos + padding - tap * dilation) // stride
          acc += dot(masked_input(group, index), phase_weights(group, tap))
      apply_bias_and_store(acc)
Group output positions by position modulo stride per axis. Cover the full output including
output_padding and empty phases. At unit stride use a single gather without phase packing."""

_PROJECTION = """Compare the full cost of a packed Tensor Core path with native FP32 or TF32x3.
Budget dot passes per K tile, bytes packed per forward, and FP32 accumulation error over K.
Try a single FP16/BF16 dot per tile when operand range, rounding and downstream sensitivity
allow it. Consider per-row scaling for range, restoring scales before bias. Scaling cannot
recover lost mantissa bits. Use higher precision or correction when required for accuracy.
Include conversion overhead and refresh packed weights when parameters change.
  Xp, Wp, scales = pack_or_cast_tiles(input, weight)
  for output_tile in parallel:
      acc = zeros_fp32()
      for k_tile in K:
          acc = tl.dot(Xp[rows, k_tile], transpose(Wp[cols, k_tile]), acc)
      value = apply_bias_and_ordered_pointwise_prefix(rescale(acc, scales))
"""

GEMM = "Fused projection:\n" + _PROJECTION + """\
      store(value)
Include residuals at their original position. Stop fusion at a cross-tile dependency.
Compare packing plus the fused multiply against a library projection plus a separate tail."""

REDUCTION = "Projection with a reduction:\n" + _PROJECTION + """\
      partial[output_tile] = reduce_tile(value, reference_axis)
  result = finish_remaining_ops(merge_matching_partials(partial))
Preserve reduction groups and counts. Merge logsumexp with stable maxima and scaled sums.
If normalization or pooling precedes the reduction, resolve its dependencies first.
Keep any projected values needed by a later residual or broadcast."""


def _is_reduction(call):
    name = call.func.attr
    if name in {"sum", "mean", "logsumexp", "amax", "amin"}:
        return True
    # torch.min(x, other) and torch.max(x, other) can be elementwise.
    if name not in {"min", "max"}:
        return False
    return any(kw.arg == "dim" for kw in call.keywords) or any(
        isinstance(arg, ast.Constant) and type(arg.value) is int for arg in call.args
    )


def select_template(arch_path: Path, model: str) -> str:
    """Route single operators and fusions without executing reference code."""
    if model == "network":
        return ""
    try:
        tree = ast.parse(arch_path.read_text(encoding="utf-8"))
    except SyntaxError:
        return ""
    reference = next((node for node in tree.body
                      if isinstance(node, ast.ClassDef) and node.name == "Model"), None)
    if reference is None:
        return ""
    calls = [node for node in ast.walk(reference)
             if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute)]
    names = {call.func.attr for call in calls}
    if names & {"ConvTranspose1d", "ConvTranspose2d", "ConvTranspose3d",
                "conv_transpose1d", "conv_transpose2d", "conv_transpose3d"}:
        return TRANSPOSE
    if names & {"Conv1d", "Conv2d", "Conv3d", "conv1d", "conv2d", "conv3d"}:
        return CONV
    if model == "fusion" and names & {"Linear", "linear", "mm", "matmul", "bmm", "addmm"}:
        return REDUCTION if any(map(_is_reduction, calls)) else GEMM
    return ""
