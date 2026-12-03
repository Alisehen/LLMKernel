"""Profile and generation contracts for single-branch hardware refinement."""
import json

from utils.kernel_io import extract_json


KNOWLEDGE = {
    "P": "Map independent work to programs. Keep grid and program_id consistent; preserve reduction dependencies.",
    "T": "Choose legal tile shapes. Check tensor-core alignment, tail masks, live registers and reuse.",
    "M": "Check coalescing, strides, warp count, pipeline buffering and resource pressure.",
}


def diagnosis(context):
    return """Choose one hardware refinement for the current Triton implementation.
P = parallel mapping, T = tiling, M = memory access and pipeline tuning.
Prefer local changes. Use P then T then M as a prior; skip, repeat or reorder
when justified. Use joint only for a specific conflict requiring two changes
in one implementation. Low utilization alone is insufficient. Use only observations
present in the input. If profiling is missing, use code and measured history.
Preserve algorithm, decomposition, fusion boundaries and interface.
Return JSON with action (local, joint or stop), bottleneck, primary_dimension,
unlock_dimensions (unique list), evidence (list of exact excerpts from code,
profile or history), coupling_reason, modification_plan and preserve_constraints
(list of decisions to keep). For stop only action and bottleneck are required.
""" + context


def parse_plan(raw, evidence_source):
    plan = extract_json(raw)
    if not isinstance(plan, dict):
        raise ValueError("Expected a plan object")
    def filled(value):
        return isinstance(value, str) and bool(value.strip())

    action = plan.get("action")
    if not filled(plan.get("bottleneck")):
        raise ValueError("Missing bottleneck or stop reason")
    if action == "stop":
        return plan
    dims = plan.get("unlock_dimensions")
    if (action not in ("local", "joint") or not isinstance(dims, list)
            or len(dims) != (1 if action == "local" else 2)
            or any(not isinstance(d, str) or d not in KNOWLEDGE for d in dims)
            or len(set(dims)) != len(dims) or plan.get("primary_dimension") not in dims):
        raise ValueError("Invalid action or dimension set")
    evidence = plan.get("evidence")
    if (not isinstance(evidence, list) or not evidence
            or not all(filled(e) and e in evidence_source for e in evidence)):
        raise ValueError("Evidence must quote observed input")
    constraints = plan.get("preserve_constraints")
    if (not isinstance(constraints, list) or not constraints or not all(map(filled, constraints))
            or not filled(plan.get("modification_plan"))
            or (action == "joint" and not filled(plan.get("coupling_reason")))):
        raise ValueError("Incomplete modification plan")
    return plan


def scope_instruction(plan):
    guidance = "\n".join(KNOWLEDGE[d] for d in plan["unlock_dimensions"])
    return ("Implement the following plan as one complete candidate. Preserve algorithm, "
            "fusion boundaries, I/O semantics and all policy decisions outside the allowed "
            "dimensions. Necessary derived changes (e.g. grid extent after tiling) are allowed.\n"
            + guidance + "\n" + json.dumps(plan, ensure_ascii=False))
