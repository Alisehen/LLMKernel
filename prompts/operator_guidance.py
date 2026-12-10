"""Select a short optimization hypothesis from the reference module's operations."""
import ast


def _name(node):
    if isinstance(node, ast.Attribute):
        return node.attr.lower()
    if isinstance(node, ast.Name):
        return node.id.lower()
    return ""


def operator_guidance(source, model):
    try:
        tree = ast.parse(source)
    except SyntaxError:
        return ""
    operations = set()
    for cls in (node for node in tree.body if isinstance(node, ast.ClassDef)):
        if model != "network" and cls.name != "Model":
            continue
        methods = {fn.name: fn for fn in cls.body if isinstance(fn, ast.FunctionDef)}
        if "forward" not in methods:
            continue
        modules = {}
        if "__init__" in methods:
            for node in ast.walk(methods["__init__"]):
                if isinstance(node, ast.Assign) and isinstance(node.value, ast.Call):
                    for target in node.targets:
                        if isinstance(target, ast.Attribute):
                            modules[_name(target)] = _name(node.value.func)
                if model == "network" and isinstance(node, ast.Call):
                    operations.add(_name(node.func))
        for node in ast.walk(methods["forward"]):
            if isinstance(node, ast.Call):
                name = _name(node.func)
                if isinstance(node.func, ast.Attribute) and _name(node.func.value) == "self":
                    name = modules.get(name, name)
                operations.add(name)
            elif isinstance(node, ast.MatMult):
                operations.add("matmul")
            elif isinstance(node, ast.For):
                operations.add("loop")

    conv = any(op.startswith("conv") for op in operations)
    transpose = any(op.replace("_", "").startswith("convtranspose") for op in operations)
    linear = bool(operations & {"linear", "mm", "bmm", "matmul", "addmm"})
    pool = any("pool" in op for op in operations)
    reduce = bool(operations & {"sum", "mean", "amax", "amin", "max", "min", "logsumexp", "softmax"})
    norm = any(op.startswith(("groupnorm", "batchnorm", "group_norm", "batch_norm")) for op in operations)

    hints = []
    if model == "single":
        if transpose:
            hints.append("For strided or dilated transposed convolution, partition outputs by reachable tap offsets; check padding, groups and boundary positions.")
        elif conv:
            hints.append("Compare direct tiled convolution with implicit GEMM at the actual channel and filter sizes. Include layout conversion and filter packing in the cost.")
        elif linear:
            hints.append("Count independent output tiles. For long K and too few tiles, consider split-K including its reduction cost; for short K, prioritize useful work per load.")
        elif reduce or norm:
            hints.append("Map the reduction to the actual axis and strides. Compare one program per row with partial reductions when rows exceed a tile.")
    elif model == "fusion":
        if transpose:
            hints.append("For stride greater than one, group output positions by convolution phase and reuse contributing taps across neighboring outputs.")
        if conv and norm and (reduce or pool):
            hints.append("If normalization feeds a reduction, accumulate channel sums and squares with convolution and derive the reduced result using live affine parameters. Preserve training statistics and any intervening nonlinearities.")
        elif conv and (reduce or pool):
            hints.append("Where convolution feeds pooling or a reduction, compute each consumer window or partial statistic in the producer tile. Check halos, axis and operation order before eliminating the dense intermediate.")
        elif linear and reduce:
            hints.append("If a projection feeds a row reduction, produce tile-local partials as the GEMM finishes. Apply intervening nonlinearities before reducing; use stable max/sum merging for logsumexp or softmax.")
        elif linear or conv:
            hints.append("Consider fusing pointwise consumers into the producer's output tile. Compare end-to-end with a tuned library producer plus a separate epilogue.")
    elif model == "network":
        if operations & {"gru", "lstm", "rnn"} or {"loop", "linear", "tanh"} <= operations:
            hints.append("Consider batching the input projection across time and keeping recurrent state on chip across steps. Derive required sequence outputs and states from the return value.")
        elif any("attention" in op or "transformer" in op for op in operations):
            hints.append("Derive token count and batch/sequence axes after patch projection. For short sequences, compare a fused encoder with separate attention, projection and normalization launches; retain every token dependency.")
        elif conv:
            hints.append("Compare the repeated convolution blocks, including layout conversions and branch concatenations. Consider shared input tiles or writing branch outputs directly into their destination slices.")
        elif linear:
            hints.append("For repeated narrow linear layers, compare cumulative launch and intermediate-buffer costs with a fused block; include weight packing and preserve inter-layer activations.")
    return ("Shape-dependent optimization options:\n" + "\n".join("- " + h for h in hints)) if hints else ""
