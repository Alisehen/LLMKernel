"""Compact advice for the Code Agent, with the original reply kept in the trace."""
from utils.kernel_io import extract_json


PROFILE_SCOPE = (
    "Use available timings to locate the largest cost across the full forward pass, counting repeated "
    "calls together. If a library operation dominates, consider it alongside its neighboring operations."
)


def adaptive_advice(history, can_restructure):
    """Choose a search direction from measured outcomes on this branch."""
    if not history:
        return "Rank opportunities by expected end-to-end gain at this shape."
    last = history[-1]
    delta = last.get("latency_delta_pct")
    if last.get("advanced"):
        return "Reassess the new bottleneck after the gain. Keep useful changes when building on them."
    if len(history) >= 2 and not history[-2].get("advanced") and can_restructure:
        return ("Two attempts without progress. Reconsider the decomposition and dataflow first. "
                "Choose A only if the source or timings support a specific structural improvement.")
    if delta is None:
        return "Address the failed validation or try a different feasible approach. Timing is unknown."
    if delta < 0:
        return "A small gain fell below the threshold. Consider a complementary change or a new direction."
    return ("Explain the regression or tie using the edited path. Consider the opposite direction "
            "or a compensating change to a coupled parameter.")


def dynamic_diagnosis(context, can_restructure):
    algorithm = (
        "A = algorithm, fusion or dataflow. Include A for a structural change, alone or with P/T/M. "
        "Use action restructure for A and name the new structure, limit and mechanism."
        if can_restructure else "Preserve the algorithm and dataflow."
    )
    return f"""Choose one high-impact experiment for the Code Agent. Reassess all dimensions each round.
{PROFILE_SCOPE}
P = mapping work to independent programs and warps. T = tile shape, reuse and work per program.
M = data movement, layout, intermediate storage and pipeline depth. {algorithm}
Preserve operand and accumulation precision. Precision reduction is outside the search space.
Consider how these choices interact. Choose only the dimensions needed to test your hypothesis.
Use action local for one hardware dimension or joint for multiple. Revisit dimensions in any order.
In why, identify the bottleneck and how prior evidence affects this choice. In direction, describe
the change and any coupling. Leave implementation to the Code Agent. Negative latency_delta_pct
means faster. Treat unverified changes as unmeasured. Attribute timings to the complete candidate.
Nsight Systems shows launch times and counts. Infer no cache, stall or occupancy counters from it.
Return one JSON object, at most 60 words. Fields: action, branch, dimensions (array of letters),
direction, why, potential (low/medium/high). No code.
{context}"""


def diagnosis(context, *, branch_hco=False, dimension=None):
    joint = ("for joint tuning, explain in why how the hardware choices constrain each other at the measured shape." if branch_hco
             else "suggest joint only when two dimensions interact.")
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
            '"potential":"medium","direction":"<optimization direction>","why":"<measured evidence>"}\n'
        )
    if not branch_hco:
        examples += '{"action":"stop","why":"No further opportunity supported by the observations."}\n'
    return f"""Advise the Code Agent on the next hardware optimization direction.
{PROFILE_SCOPE}
P = parallel mapping, T = tiling, M = memory and pipeline. Prefer local work;
""" + joint + """ Use measured observations or code.
Nsight Systems gives launch timing, counts and geometry. Do not infer cache hits,
stalls or achieved occupancy from a trace. With no profile, use code and history.
Earlier attempts include sampled source edits and correctness. Negative latency_delta_pct means faster.
Use the current source as the retained configuration. Compare the most relevant earlier change:
identify the knob and direction, what stayed fixed, and the measured effect when available.
A failed change on one tile axis or pipeline setting does not rule out the whole dimension.
Explain why this change could help; a hot kernel alone does not identify the cause.
An unverified implementation gives no performance evidence. Source edits alone do not prove hardware effects.
Reply with JSON only, at most 45 words total. No implementation steps or code.
""" + ("If isolated_tuning_effect is unknown, attribute the timing only to the complete candidate.\n"
       if branch_hco else "") + examples + context


def brief(value, limit):
    return " ".join(value.split())[:limit] if isinstance(value, str) else ""


def parse_plan(raw, *, branches=None, allow_restructure=False, dimension=None):
    plan = extract_json(raw)
    if not isinstance(plan, dict):
        raise ValueError("Expected one JSON object")
    action = brief(plan.get("action"), 16).lower()
    actions = ["local"] if dimension else ["local", "joint"]
    if branches is None:
        actions.append("stop")
    if allow_restructure:
        actions.append("restructure")
    dims = plan.get("dimensions") or plan.get("unlock_dimensions") or []
    dims = dims if isinstance(dims, list) else [dims]
    requested = [brief(value, 12).upper() for value in [plan.get("primary_dimension"), *dims]]
    if "A" in requested:
        if not allow_restructure:
            raise ValueError("Algorithm changes are disabled")
        if action in ("local", "joint"):
            action = "restructure"
    if action not in actions:
        raise ValueError("Choose one of: " + ", ".join(actions))
    direction = plan.get("direction")
    if isinstance(direction, dict) and action == "restructure":
        # Some providers group the three structural fields under direction.
        plan = {**direction, **plan}
        direction = plan.get("mechanism") or plan.get("structure")
    direction = brief(direction or plan.get("bottleneck"), 180)
    why = brief(plan.get("why") or plan.get("coupling_reason") or plan.get("bottleneck"), 180)
    if action != "stop" and not direction:
        raise ValueError("Give one short optimization direction")
    dimensions = ["A"] if action == "restructure" else []
    for dim in requested:
        if dim in ("P", "T", "M") and dim not in dimensions:
            dimensions.append(dim)
    if dimension and action == "restructure":
        dimensions = ["A"]
    if dimension and action in ("local", "joint"):
        if action == "joint" or any(d != dimension for d in dimensions):
            raise ValueError(f"Choose local tuning on dimension {dimension} for this stage")
        dimensions = [dimension]
    result = dict(action=action, dimensions=dimensions if branches is not None else dimensions[:2], direction=direction, why=why)
    if branches is not None and action != "stop":
        branch = brief(plan.get("branch"), 16)
        if branch not in branches or not why:
            raise ValueError("Choose a listed branch and give evidence")
        result.update(branch=branch, potential=brief(plan.get("potential"), 12))
    if action == "restructure":
        for key in ("structure", "limit", "mechanism"):
            result[key] = brief(plan.get(key), 160)
        result["structure"] = result["structure"] or direction
        result["limit"] = result["limit"] or why
        result["mechanism"] = result["mechanism"] or direction
    return result


def scope_instruction(plan):
    if plan["action"] == "restructure":
        hardware = [dim for dim in plan["dimensions"] if dim != "A"]
        coupling = ("Co-design the new structure with " + ", ".join(hardware) +
                    " (P: parallelism, T: tiling, M: memory/pipeline). " if hardware else "")
        return (coupling + f"Implement {plan['structure']}: {plan['direction']}. "
                f"Structural limit: {plan['limit']}. Change: {plan['mechanism']}. "
                "Preserve the operator interface and semantics. Return complete code.")
    return (f"Profile Agent advice ({plan['action']}, {', '.join(plan['dimensions'])}): "
            f"{plan['direction']}. Observation: {plan['why']}. "
            "Choose the concrete implementation, including necessary derived changes. "
            "Keep the algorithm, fusion boundaries and operator semantics. "
            "Produce one complete candidate; output only the required code.")
