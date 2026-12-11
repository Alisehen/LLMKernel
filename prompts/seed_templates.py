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

TRANSPOSE_POOL = """Transposed convolution driven by pooled outputs:
  assign each program a tile of pooled outputs and stage the shared input halo
  for each valid point p in a pooling window, use only taps satisfying
      (p + padding - tap * dilation) % stride == 0 on every convolution axis
  finish channel accumulation, bias and ordered pointwise work before pooling
  merge pool results locally, emitting only final values or compact partials
For stride two in 3D, reuse a patch across the eight parity classes. Include bias-only
positions, output padding and exact pooling divisors. Never commute negative scales
through max. For training BatchNorm, compute moments over ALL convolution positions
including discarded borders, update running statistics, then normalize pooled sums
only for a directly following average pool with correct boundary counts. Resolve
normalization dependencies and preserve the original order of all nonlinear operations.
""" + _CONV_COST

TRANSPOSE_LSE = """Transposed convolution with logsumexp:
  own a spatial tile, gather valid input taps by output phase and reuse input loads
  finish each channel including bias before computing the channel maximum and exp sum
  merge channel blocks by rescaling each partial sum to the common maximum
For a small channel count keep all channel values on chip. Avoid writing the expanded
volume. Respect the actual reduction axis, infinities and the exact nonlinear tail.
""" + _CONV_COST

CONV_AVG_POOL = """Convolution followed by average pooling:
For a directly adjacent linear pair, tile the pooled grid. For each filter tap,
average its sampled input over the valid output window, then contract with the
filter. Reuse overlapping sums. Account for convolution stride, pooling padding,
divisor and bias contribution at boundaries. Compare this with pooling completed
convolution tiles locally. Never move pooling across a nonlinearity. Fuse subsequent
pointwise work and emit partial sums only after that work when a final sum is required.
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
For extrema, keep one running value per surviving lane across tiles of the reduced
axis. Avoid the full activation tensor. Mask invalid lanes with the reduction identity.
Preserve tie and NaN semantics.
""" + _CONV_COST

CONV_MIN_SOFTMAX = """Convolution with minimum followed by softmax:
For a depth minimum followed by channel softmax, own a spatial tile and stream depth
slabs, updating per-channel minima after each complete convolution and bias. Merge
all depth partials before computing a stable softmax across the full channel axis.
Mask tails with the correct identities and preserve NaN behavior. Follow the reference
axes if they differ. Compare storing compact partial minima with retaining them on chip.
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

CONV_SKETCHES = (CONV, LOW_CHANNEL_CONV, CONV1D, TRANSPOSE, TRANSPOSE_POOL,
                 TRANSPOSE_LSE, CONV_AVG_POOL, CONV_REDUCTION, CONV_MIN_SOFTMAX, CONV_GROUP_MEAN)

RECURRENT = """Recurrent sequence with dependent time steps:
  batch independent input projections across time, combining gate matrices where possible
  advance the recurrent state in time order, fusing gates and state updates
  batch output projections for all requested steps or write just the requested states
For a concatenated input and hidden projection, split the weight columns and add bias
once. Compare a persistent Triton program owning a full state with chunked execution.
For stacked layers consider a wavefront: each tile needs the previous time state and
the lower layer's corresponding outputs. Use launch boundaries for cross-program
dependencies, never spin-wait between Triton programs. Respect reverse directions,
gate order, initial states, dropout and every returned projection. Check cumulative
rounding over the full sequence. Count synchronization and state traffic per step."""

_POOL_NAMES = {prefix + str(dim) + "d" for dim in (1, 2, 3)
               for prefix in ("AvgPool", "MaxPool", "avg_pool", "max_pool",
                              "AdaptiveAvgPool", "AdaptiveMaxPool",
                              "adaptive_avg_pool", "adaptive_max_pool")}
_AVG_POOL_NAMES = {f"{prefix}{dim}d" for dim in (1, 2, 3)
                   for prefix in ("AvgPool", "avg_pool")}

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

_MM_COST = """Use both live operands. Compare a single FP16 or rounded TF32 product per K tile
with compensated products as accuracy requires. Accumulate in FP32. Account for packing
on every call, signed values, cancellation and output dtype. Never assume a sample range."""

BATCHED_MM = """Batched GEMM with independent operands:
  map batch and grouped M/N tiles to one launch, honoring both batch strides
  keep a tile accumulator over K, then store directly into its batch slice
Group neighbors within a batch for L2 panel reuse. Compare casting during coalesced
loads with packing both operands in a single pass. Avoid a Python loop over batches,
a block-diagonal expansion or a cross-batch product.
""" + _MM_COST

LONG_K_MM = """Long-K GEMM with few output tiles:
  launch (output tile, K partition) programs covering disjoint, balanced K intervals
  accumulate FP32 partial tiles and reduce the partition axis in a second launch
Size the split count from output grid size and SM count. Aim for several waves while
bounding partial-buffer traffic. Align partitions to dot tiles, mask the last interval
and include the merge in timing. Compare on-load conversion with writing huge packed
operands. Check error over the full K, including accumulation across partitions.
""" + _MM_COST

SHORT_K_MM = """Short-K GEMM with a large output:
  keep the short reduction in one program per output tile and unroll full K tiles
  store each contiguous output segment once, masking the tails
Avoid split-K and output-sized temporaries. Compare wide stores with register pressure.
Reuse small operand panels across nearby tiles. Prepack only if reuse pays for the pass.
""" + _MM_COST

TRIANGULAR_MM = """Triangular output GEMM:
  skip wholly masked output tiles, ensuring their storage is explicitly zero
  apply the exact diagonal mask on boundary tiles and use dense dots inside active tiles
Only when BOTH inputs are guaranteed triangular in the same orientation, restrict k
for (i,j) to [i,j] inclusive for upper, [j,i] for lower. Use the union over a tile,
round outward and mask boundary contributions. For general operands with an output
mask, retain the full K. Compare compact triangular scheduling with an early tile exit.
Balance long and short tiles. Include zero-fill and any packing in timing.
""" + _MM_COST

TRANSPOSED_MM = """GEMM with transposed operands:
  derive logical M, N and K strides for each operand from its physical storage
  load along the contiguous physical axis and transpose tiles in registers as needed
  accumulate directly into contiguous output tiles, grouping neighbors for L2 reuse
Avoid a full transpose followed by a separate cast. Compare direct strided dots with
one fused cast and layout pack per operand. If both are transposed, also consider
computing tiles of B @ A and transposing each result tile before the final store.
""" + _MM_COST

MM_SKETCHES = (BATCHED_MM, LONG_K_MM, SHORT_K_MM, TRIANGULAR_MM, TRANSPOSED_MM)

LOG_SOFTMAX = """Stable log-softmax over a reduction axis:
For a row too wide for one program, partition it into coalesced chunks.
  emit FP32 pairs (m = max(x), s = sum(exp(x - m))) per chunk
  merge at M = max(m) with S = sum(s * exp(m - M)) per row
  reread input and write (x - M) - log(S) directly
Compare a streaming row reduction with parallel chunks and a small merge kernel.
Keep scratch proportional to chunk count. Avoid storing full exponentials or taking
log of rounded probabilities. Respect actual dim and strides, mask tails, handle
all-negative-infinity chunks and match reference nonfinite semantics.
"""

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


def _matrix_template(tree, calls, names):
    if names & {"triu", "tril"}:
        return TRIANGULAR_MM
    if "bmm" in names:
        return BATCHED_MM
    products = [c for c in calls if c.func.attr in {"mm", "matmul"}]
    if any(isinstance(n, ast.Attribute) and n.attr in {"T", "mT", "t", "transpose"}
           for c in products for n in ast.walk(c)):
        return TRANSPOSED_MM

    # Only specialize a known pair of rank-two inputs. Never execute benchmark code.
    constants = {}
    def dimension(node):
        if isinstance(node, ast.Name):
            return constants.get(node.id)
        if isinstance(node, ast.Constant) and type(node.value) is int and node.value > 0:
            return node.value
        if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Mult):
            a, b = dimension(node.left), dimension(node.right)
            if a and b and a * b <= 2**63 - 1:
                return a * b
        return None

    for node in tree.body:
        if isinstance(node, ast.Assign):
            for target in node.targets:
                if isinstance(target, ast.Name):
                    constants[target.id] = dimension(node.value)
    inputs = next((n for n in tree.body if isinstance(n, ast.FunctionDef)
                   and n.name == "get_inputs"), None)
    if inputs is None:
        return MATMUL
    shapes = {}
    for node in inputs.body:
        if isinstance(node, ast.Assign) and len(node.targets) == 1:
            target, value = node.targets[0], node.value
            if isinstance(target, ast.Name) and isinstance(value, ast.Call) and (
                isinstance(value.func, ast.Attribute) and value.func.attr in {"rand", "randn"}
            ):
                shapes[target.id] = tuple(map(dimension, value.args))
        if isinstance(node, ast.Return) and isinstance(node.value, (ast.List, ast.Tuple)):
            pair = [shapes.get(x.id, ()) for x in node.value.elts if isinstance(x, ast.Name)]
            if len(pair) == 2 and all(len(shape) == 2 and all(shape) for shape in pair):
                (m, k), (k2, n) = pair
                if k == k2 and min(m, n) > 1:
                    if k >= 8 * max(m, n):
                        return LONG_K_MM
                    if 8 * k <= min(m, n):
                        return SHORT_K_MM
    return MATMUL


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
        # Hand-written vanilla cells can expose a recurrent projection inside a loop.
        if names & {"RNN", "LSTM", "GRU", "RNNCell", "LSTMCell", "GRUCell"} or (
            {"i2h", "tanh", "cat"} <= names
            and any(isinstance(n, (ast.For, ast.While)) for n in ast.walk(reference))
        ):
            return RECURRENT
        layers = {name for name in names if name[0].isupper()}
        if {"Sequential", "Linear"} <= layers <= {"Sequential", "Linear", "ReLU"}:
            return MLP
        return ""
    if names & {"ConvTranspose1d", "ConvTranspose2d", "ConvTranspose3d",
                "conv_transpose1d", "conv_transpose2d", "conv_transpose3d"}:
        if model == "fusion" and names & _POOL_NAMES:
            return TRANSPOSE_POOL
        if model == "fusion" and "logsumexp" in names:
            return TRANSPOSE_LSE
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
            if reductions & {"min", "amin"} and names & {"softmax", "Softmax"}:
                return CONV_MIN_SOFTMAX
            if names & _AVG_POOL_NAMES:
                return CONV_AVG_POOL
            if reductions and not any("norm" in name.lower() for name in names):
                return CONV_REDUCTION
        if names & {"Conv1d", "conv1d"}:
            return CONV1D
        return LOW_CHANNEL_CONV if _few_input_channels(tree, calls) else CONV
    if model == "fusion" and names & {"Linear", "linear", "mm", "matmul", "bmm", "addmm"}:
        return REDUCTION if any(map(_is_reduction, calls)) else GEMM
    if model == "single" and names & {"log_softmax", "LogSoftmax"}:
        return LOG_SOFTMAX
    if model == "single" and names & {"mm", "matmul", "bmm"}:
        return _matrix_template(tree, calls, names)
    return ""
