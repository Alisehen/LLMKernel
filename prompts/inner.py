"""Compact advice for the Code Agent, with the original reply kept in the trace."""
from utils.kernel_io import extract_json


GEMM_ADVICE = (
    "When library GEMM dominates, keep it unless a replacement has a concrete throughput advantage "
    "at this shape. Account for dot passes, packing and available parallel tiles. Avoid expanding a "
    "dense GEMM into elementwise FMA outer products. If library internals are inaccessible, target "
    "an exposed control or adjacent data movement within scope."
)


def diagnosis(context, *, branch_hco=False, dimension=None, allow_stop=False):
    joint = (
        "For joint tuning name an independent change per dimension in direction and the tradeoff in why. "
        "P+T: offset fewer tiles with a mapping change. P+M: account for duplicated loads. "
        "T+M: if deeper stages or larger BK grow buffering, consider shrinking BM or BN. "
        "Check resident work and accumulator size before sacrificing reuse. "
        "Use P+T+M only if all three interact. A grid size derived from a tile alone is local T."
        if branch_hco else "Suggest joint only when two dimensions interact."
    )
    if dimension:
        joint = f"For ordinary tuning choose local with dimensions=[{dimension!r}] only. Joint tuning is disabled."
    examples = """Examples:
{"action":"local","dimensions":["M"],"direction":"Avoid the extra copy","why":"The trace shows a copy on every forward."}
{"action":"joint","dimensions":["P","T"],"direction":"Balance tile reuse and parallelism","why":"Larger tiles reduce the number of independent output blocks."}
"""
    if dimension:
        examples = (
            'Ordinary tuning JSON format (fill in the evidence and choose a listed branch):\n'
            f'{{"action":"local","dimensions":["{dimension}"],"branch":"<branch ID>",'
            '"direction":"<optimization direction>","why":"<measured evidence>"}\n'
        )
    elif branch_hco:
        examples = (
            'Ordinary tuning JSON format (select one action and list only its dimensions):\n'
            '{"action":"<local or joint>","dimensions":["<axis>"],"branch":"<branch ID>",'
            '"direction":"<specific changes>","why":"<evidence and tradeoff>"}\n'
            'Use local for one axis and joint for two or three independently adjusted axes.\n'
        )
    if branch_hco and allow_stop:
        examples += (
            'You may stop before any generation if no credible untried gain remains across all '
            'allowed options. Cite the limiting evidence. Beating Torch, missing counters or '
            'one failed attempt alone do not justify stopping. For stop return only '
            '{"action":"stop","why":"<specific evidence>"}\n'
        )
    elif not branch_hco:
        examples += '{"action":"stop","why":"No further opportunity supported by the observations."}\n'
    return GEMM_ADVICE + "\n" + """Advise the Code Agent on the next hardware optimization direction.
Rank costs by estimated ms/forward against benchmark latency. Nsight ms/forward already sums
repeated launches. If a large gap remains, check missing work and dispatch before tuning the
top captured kernel. A high captured share alone cannot establish end-to-end dominance. If a library operation dominates, consider it alongside its neighboring operations.
For multi-kernel pipelines, group packing, transforms and conversions by role. Check their
combined time before tuning the contraction. Target the largest cost reachable in this stage.
Check dispatch guards against the warmed forward (training, grad mode, shape) and kernel launches. Profiling and timing use eval mode with ordinary grad and cuDNN settings. Confirm dispatch from the observed calls.
In why, identify the active hotspot and its measured share when available. If a fast path is
inactive, estimate which work it could cover; target the remaining dominant work if larger.
For incomplete traces, label coverage as an estimate. Tie the gain to intermediate bytes,
repeated launches or arithmetic at this shape. Account for packing costs and any cached work.
Only suggest caching weight-derived data with invalidation on updates. Leave numerical
validation to the evaluator. Every forward must compute from its current input.
P = parallel mapping, T = tiling, M = memory and pipeline. Choose the action that addresses the measured cost.
""" + joint + """ Use measured observations or code.
Nsight Systems gives launch timing and counts. Do not infer cache hits,
stalls or achieved occupancy from a trace. With no profile, use code and history.
Earlier attempts include sampled source edits and correctness. Negative latency_delta_pct means faster.
Use the current source as the retained configuration. Compare the most relevant earlier change:
identify the knob and direction, what stayed fixed, and the measured effect when available.
A failed change on one tile axis or pipeline setting does not rule out the whole dimension.
For a dominant kernel, identify one repeated cost in its executed loop (e.g. patch reloads or a state exchange per step). Suggest a comparison at fixed precision to test its impact; kernel time alone cannot isolate it.
An unverified implementation gives no performance evidence. Source edits alone do not prove hardware effects.
Reply with JSON only, at most 45 words total. No implementation steps or code.
""" + ("If isolated_tuning_effect is unknown, attribute the timing only to the complete candidate.\n"
       if branch_hco else "") + examples + context


def brief(value, limit):
    return " ".join(value.split())[:limit] if isinstance(value, str) else ""


def parse_plan(raw, *, branches=None, allow_restructure=False, dimension=None, allow_stop=False):
    plan = extract_json(raw)
    if not isinstance(plan, dict):
        raise ValueError("Expected one JSON object")
    action = brief(plan.get("action"), 16).lower()
    actions = ["local"] if dimension else ["local", "joint"]
    if branches is None or allow_stop:
        actions.append("stop")
    if allow_restructure:
        actions.append("restructure")
    if action not in actions:
        raise ValueError("Choose one of: " + ", ".join(actions))
    direction = brief(plan.get("direction"), 180)
    if action == "restructure" and not direction:
        direction = brief(plan.get("mechanism"), 160)
    direction = direction or brief(plan.get("bottleneck"), 180)
    why = brief(plan.get("why") or plan.get("coupling_reason") or plan.get("bottleneck"), 180)
    if action == "stop" and branches is not None and not why:
        raise ValueError("Give evidence for stopping")
    if action != "stop" and not direction:
        raise ValueError("Give one short optimization direction")
    dims = plan.get("dimensions") or plan.get("unlock_dimensions") or []
    dims = dims if isinstance(dims, list) else [dims]
    dimensions = []
    for value in [plan.get("primary_dimension"), *dims]:
        dim = brief(value, 12).upper()
        if dim in ("P", "T", "M") and dim not in dimensions:
            dimensions.append(dim)
    if dimension and action in ("local", "joint"):
        if action == "joint" or any(d != dimension for d in dimensions):
            raise ValueError(f"Choose local tuning on dimension {dimension} for this stage")
        dimensions = [dimension]
    result = dict(action=action, dimensions=dimensions if branches is not None else dimensions[:2], direction=direction, why=why)
    if branches is not None and action != "stop":
        branch = brief(plan.get("branch"), 16)
        if branch not in branches or not why:
            raise ValueError("Choose a listed branch and give evidence")
        result["branch"] = branch
    if action == "restructure":
        for key in ("structure", "limit", "mechanism"):
            result[key] = brief(plan.get(key), 160)
            if not result[key]:
                raise ValueError(f"Restructure requires {key}")
    return result


def scope_instruction(plan):
    if plan["action"] == "restructure":
        direction = "" if plan["direction"] == plan["mechanism"] else f" Direction: {plan['direction']}."
        return (f"{GEMM_ADVICE}\nImplement {plan['structure']}.{direction} "
                f"Structural limit: {plan['limit']}. Change: {plan['mechanism']}. "
                f"Evidence and overhead: {plan['why']}. Avoid moving the cost into packing, "
                "synchronization or partial reductions. Preserve the operator interface and semantics. "
                "Return complete code.")
    joint = ""
    if plan["action"] == "joint":
        joint = (
            "Coordinate a concrete change for each advised dimension on the measured path "
            "(P: program or warp mapping, T: tile shape, M: loads or pipeline). "
            "Balance accumulator footprint (BM*BN) and staged operands "
            "(stages*BK*(BM+BN) for dense equal-width tiles). Account for padding and dtype. "
            "If pressure grows, compensate with tile shape, pipeline or mapping within scope. "
            "Check effective settings at the measured shape. Keep unrelated dispatch and precision fixed. "
            "A mechanically resized grid alone does not count as a mapping change. "
        )
    return (f"{GEMM_ADVICE}\nProfile Agent advice ({plan['action']}, {', '.join(plan['dimensions'])}): "
            f"{plan['direction']}. Observation: {plan['why']}. {joint}"
            "Choose the concrete implementation, including necessary derived changes. "
            "Keep the algorithm, fusion boundaries and operator semantics. "
            "Produce one complete candidate; output only the required code.")
