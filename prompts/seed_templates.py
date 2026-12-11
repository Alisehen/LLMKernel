"""Optional implementation sketches selected from the reference model."""
import ast
from pathlib import Path

_CONV_COST = """Compare the end-to-end cost of packing channels contiguously once per forward versus
casting native tiles. Start with one FP16 or explicitly rounded TF32 dot per K tile and
FP32 accumulation when accurate. Count TF32x3 and high/low correction as multiple products.
Use compensation where range, reduction length or downstream sensitivity requires it.
Include layout conversion and launch costs. Refresh packed filters when parameters change."""

LOW_CHANNEL_CONV = """Few-channel spatial convolution with a wide filter reduction:
  K = channels_per_group * product(filter_extents)
  pack filters as [K, output_channels_per_group] with zero-filled tail lanes
  for batch, group, spatial_tile, channel_tile in parallel:
      acc = zeros_fp32()
      for k_tile in ceil_div(K, BK):
          patch = gather_valid_taps_or_zero(input, spatial_tile, k_tile)
          acc = dot(patch, packed_filters[k_tile, channel_tile], acc)
      apply_bias_then_consumer_or_store(acc)
First try ONE Tensor Core product per K tile with FP32 accumulation. Compare rounded TF32
operands with FP16 packing when range and error permit. Scaling can protect range only.
Use compensation if accuracy requires it. Count TF32x3 and high/low cross terms as multiple
products even when expressed as one call.
For strided 2D, compare direct gathers from native planes with staging the shared halo.
For dense 3D, consider converting each input voxel once per forward, packing filter rows
to an aligned width and reusing precomputed tap offsets across adjacent output rows.
Compare extra padded lanes and conversion traffic against saved indexing and casts.
Mask each row boundary. Preserve groups, stride, dilation, padding and output layout."""

CONV = """Implicit GEMM convolution:
  for group, spatial_tile, output_channel_tile in parallel:
      acc = zeros_fp32()
      for k_tile in flattened_filter_taps_and_group_channels:
          tap, channel = decode(k_tile)
          patch = masked_load(group, channel, output_pos * stride - padding + tap * dilation)
          acc = dot(cast_tile(patch), packed_filter[group, k_tile, output_channel_tile], acc)
      apply_bias_then_consumer_or_store(acc)
Pack filters in tap-major order with contiguous channel blocks. For wide input planes,
compare computing adjacent outputs together with a channels-last input pack. Reuse shifted
loads across neighboring windows without recomputing addresses for every output channel.
For overlapping patches, reuse an input halo. With stride or dilation, count distinct
sampled positions before staging. Avoid materializing im2col. For depthwise consider direct tiles.
""" + _CONV_COST

TRANSPOSE = """Transposed convolution by output phase:
  for group, phase, output_tile in parallel:
      acc = zeros_fp32()
      for tap with (phase + padding - tap * dilation) divisible by stride:
          index = (output_pos + padding - tap * dilation) // stride
          acc = dot(cast_tile(masked_input(group, index)), phase_weights(group, tap), acc)
      apply_bias_and_store(acc)
Group output positions by position modulo stride per axis. Cover the full output including
output_padding and empty phases. Batch phases sharing an input tile to reuse its loads.
At unit stride reverse taps with adjusted padding. For overlapping wide filters, compute
two adjacent outputs from a shared input strip with shifted filter columns. Interleave stores.
For stride > 1, consider folding phases into the output-channel dimension of a single
packed GEMM over shared input tiles. Scatter to the correct spatial lanes and fuse ordered
pointwise consumers before storing. Compare padded phase work with separate phase tiles.
""" + _CONV_COST

CONV1D = """Strided or dilated 1D convolution:
  map a tile to neighboring output positions and a block of output channels
  for each filter tap t, load x[..., position * stride - padding + t * dilation]
  contract over contiguous channel blocks, accumulating all taps before bias
Compare native channel-major planes with packing sampled rows. For stride > 1, group
positions by residue when this makes reads contiguous. Avoid staging unused halo gaps.
""" + _CONV_COST

CONV_REDUCTION = """Convolution with a cross-tile reduction:
  produce a spatial tile and an output-channel block with an implicit GEMM
  apply the required prefix in order; resolve pooling or other cross-tile dependencies first
  reduce along the specified axis, then merge all matching partials
For channel minima/maxima, compare keeping one running extremum per spatial lane
across channel blocks with writing one partial per block. Avoid the full activation
tensor. Mask invalid lanes with the reduction identity. Preserve tie and NaN semantics.
""" + _CONV_COST

CONV_GROUP_MEAN = """Convolution followed by GroupNorm and mean:
When the final mean spans all spatial axes directly after GroupNorm, preserve any
pre-normalization activations and accumulate spatial counts, means and centered second
moments of the actual normalization input per sample and channel. Merge partials stably; derive each group's biased
variance including between-channel variation. Apply each live channel's gamma and beta
to its normalized mean with the original epsilon, then reduce only requested axes.
Avoid writing the full activation. Never assume equal scales, zero output or skip convolution.
For few input channels flatten taps and channels together into the contraction K.
""" + _CONV_COST

CONV_SKETCHES = (CONV, LOW_CHANNEL_CONV, CONV1D, TRANSPOSE, CONV_REDUCTION, CONV_GROUP_MEAN)

MATMUL = """Dense matrix product with two live inputs:
For wide dense tiles, follow the logical operand strides and batch dimensions:
  pack A by row and B by column each forward when conversion pays for itself
  accumulate tiled Tensor Core products in FP32 over the full K
  restore operand scales and write the complete output
Compare a single reduced-precision dot with compensated products at the required accuracy.
For operands with a large common offset, consider centering before packing and restoring
the row, column and constant terms in the epilogue. Include statistics and packing time.
Symmetric inputs need not produce a symmetric product. Keep required triangular masks.
For a single output column, compare a direct row reduction without packing."""

MLP = """Sequential dense layers:
  pack stable weights once per parameter version
  for layer in execution order:
      compute projection with FP32 accumulation, then bias and the specified activation
      write directly in the next layer's operand layout when feasible
Compare cost across the entire chain. Count dot passes per layer and intermediate repacks.
Consider one reduced-precision dot for tolerant layers and higher precision where accumulated
error matters. Preserve every nonlinearity and return the required output dtype."""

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


def _few_input_channels(tree, calls):
    """Recognize literal channel counts and KernelBench's module-level in_channels."""
    constants = {
        target.id: node.value
        for node in tree.body if isinstance(node, ast.Assign)
        for target in node.targets if isinstance(target, ast.Name)
    }
    for call in calls:
        if call.func.attr not in {"Conv2d", "Conv3d"}:
            continue
        channels = next((kw.value for kw in call.keywords if kw.arg == "in_channels"),
                        call.args[0] if call.args else None)
        if isinstance(channels, ast.Name):
            channels = constants.get(channels.id)
        if isinstance(channels, ast.Constant) and type(channels.value) is int and 1 <= channels.value <= 4:
            return True
    return False


def select_template(arch_path: Path, model: str) -> str:
    """Route single operators and fusions without executing reference code."""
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
    if model == "network":
        layers = {name for name in names if name[0].isupper()}
        if {"Sequential", "Linear"} <= layers <= {"Sequential", "Linear", "ReLU"}:
            return MLP
        return ""
    if names & {"ConvTranspose1d", "ConvTranspose2d", "ConvTranspose3d",
                "conv_transpose1d", "conv_transpose2d", "conv_transpose3d"}:
        return TRANSPOSE
    if names & {"Conv1d", "Conv2d", "Conv3d", "conv1d", "conv2d", "conv3d"}:
        if model == "fusion":
            forward = next((n for n in reference.body if isinstance(n, ast.FunctionDef)
                            and n.name == "forward"), None)
            reductions = {c.func.attr for c in (ast.walk(forward) if forward else ())
                          if isinstance(c, ast.Call) and isinstance(c.func, ast.Attribute)
                          and _is_reduction(c)}
            if "mean" in reductions and names & {"GroupNorm", "group_norm"}:
                return CONV_GROUP_MEAN
            if reductions and not any("norm" in name.lower() for name in names):
                return CONV_REDUCTION
        if names & {"Conv1d", "conv1d"}:
            return CONV1D
        return LOW_CHANNEL_CONV if _few_input_channels(tree, calls) else CONV
    if model == "fusion" and names & {"Linear", "linear", "mm", "matmul", "bmm", "addmm"}:
        return REDUCTION if any(map(_is_reduction, calls)) else GEMM
    if model == "single" and names & {"mm", "matmul", "bmm"}:
        return MATMUL
    return ""
