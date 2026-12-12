"""Additional instructions used only for branch-aware HCO."""
import json
import re


def implementation_evidence(kernel):
    """Measured status plus concrete source cues; labels alone may describe a fallback."""
    metrics = kernel.metrics or {}
    verified = bool(metrics.get("runnable") and metrics.get("max_abs_err", -1) >= 0)
    code = kernel.code
    label = re.search(r"(?im)^\s*#\s*algorithm\s*:\s*(.+)$", code)
    symbols = re.findall(r"(?m)^def\s+(\w+)\(", code)
    calls = list(dict.fromkeys(re.findall(r"(?:tl|torch|F)\.[A-Za-z_]\w*|\b\w+(?=\[grid\])", code)))
    entry = {"status": "verified" if verified else "unverified",
             "description": label.group(1)[:200] if label else "",
             "functions": symbols[:12], "operations": calls[:20]}
    if verified:
        entry["latency_ms"] = round(metrics["test_latency_ms"]["avg"], 5)
    else:
        error = str(metrics.get("message") or "").strip() or "No verified timing"
        entry["error"] = error.splitlines()[-1][:160]
    return entry


def algorithm_forms(current_id, history):
    return f"""
Analyze {current_id}. Use the implementations evaluated so far.
Implementation inventory and prior refinement attempts:
{json.dumps(history, ensure_ascii=False)}
Compare all seeds and refinements by their actual dataflow and measured cost.
If they share a bottleneck, prioritize a viable missing approach. For example:
- Direct convolution: consider implicit GEMM, Winograd or FFT when reuse pays for transforms.
- Native FP32 GEMM: consider packed Tensor Core operands at the required accuracy.
- Separate or tail-only fusion: compute consumer statistics inside producer tiles.
- Layer-by-layer execution: share layouts across layers or keep recurrent state on chip.
Use only applicable ideas. In the plan, link the change to the cost it removes.
Reuse known structure labels. Avoid regenerating a tested form:
if proposing a related form, name the prior implementation and explain the
specific untested change that could overcome its measured limitation. A failed
implementation does not rule out its algorithm. If there is no such opportunity,
return worth_optimizing=no. Keep the existing JSON, adding short "structure"
and "alternative" fields. Do not invent performance or hardware evidence."""


def schedule(stage, active, cards, can_restructure, history=()):
    rule = ("For restructure, cite a limit on the executed path at the measured input shape "
            "in limit (e.g., repeated work, intermediate traffic, or too few independent blocks). "
            "Name the new form in structure and explain in mechanism how its dataflow or work "
            "partition addresses that limit."
            if can_restructure else "Structural changes are disabled in this stage.")
    feedback = ""
    if len(history) >= 2 and all(
        attempt["outcome"] == "insufficient_gain" and attempt["correctness"] == "passed"
        for attempt in history[-2:]
    ):
        feedback = (
            "The last two verified attempts on the current branch missed the promotion threshold. "
            "Identify the dominant cost they left in place and check whether the intended path ran. "
        )
        if can_restructure:
            feedback += (
                "If the executed structure causes that cost, prefer action=restructure with a viable "
                "new form that removes it. Otherwise consider a distinct hardware hypothesis."
            )
        else:
            feedback += "Consider a different cause of that cost within the allowed tuning scope."
    return f"""
Shared hardware stage: {stage}. Current branch: {active}.
If proceeding, choose one branch for this stage. Stay on the current branch unless another has
a concrete stage-specific advantage worth the cost. Never switch just to try
an unvisited branch. Stages are not replayed. Use prior attempts to choose the next change. Include branch ID, potential (high/medium/low), direction and why
(evidence and validation cost) in the same diagnosis. {rule}
{feedback}
Branch evidence:
{cards}"""


def search_options(args):
    """Resolve per-task defaults without mutating the batch's shared namespace."""
    adaptive = (args.branch_hco and args.joint_tuning and args.restructure
                and args.branch_policy in ("full", "restructure") and not args.matched_seed_budget)
    return dict(
        adaptive_seeds=adaptive and args.num_seeds == 2 and not getattr(args, "no_adaptive_seeds", False),
        early_stop=adaptive and not getattr(args, "no_early_stop", False),
    )


SEED_DECISION = """
In the same JSON add "second_seed" (short distinct algorithm or empty string) and
"seed_reason" (one sentence about the dominant cost at this shape). Decide independently
of worth_optimizing, which controls refinement of the current seed only. Request a fresh
seed only for a materially different decomposition or dataflow with plausible net savings
after conversion and launch costs. Reserve that approach for the new seed. If only one
new structure looks promising, assign it to the new seed and avoid duplicating it in
the refinement. Tile, warp and pipeline changes alone belong to hardware tuning."""


def seed_decision(reply):
    from utils.kernel_io import extract_json
    try:
        data = extract_json(reply)
    except ValueError:
        data = None
    if not isinstance(data, dict) or not isinstance(data.get("second_seed"), str):
        return dict(generate=False, structure="", reason="missing_or_invalid_decision")
    form = " ".join(data["second_seed"].split())[:240]
    if form.lower() in ("none", "no", "null", "false", "n/a", "yes", "true"):
        form = ""
    return dict(generate=bool(form), structure=form, reason=str(data.get("seed_reason", ""))[:200])
