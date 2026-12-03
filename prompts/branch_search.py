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
Analyze {current_id}. Both seeds were already generated and evaluated.
Implementation inventory and prior refinement attempts:
{json.dumps(history, ensure_ascii=False)}
Compare decomposition, workspace, fusion boundaries and measured latency.
For convolution consider direct convolution, implicit GEMM or Winograd only
when suitable. Reuse known structure labels. Avoid regenerating a tested form:
if proposing a related form, name the prior implementation and explain the
specific untested change that could overcome its measured limitation. A failed
implementation does not rule out its algorithm. If there is no such opportunity,
return worth_optimizing=no. Keep the existing JSON, adding short "structure"
and "alternative" fields. Do not invent performance or hardware evidence."""


def schedule(stage, active, cards, can_restructure, history):
    recent = history[-2:]
    budget_advice = ""
    if len(recent) == 2 and all(attempt["outcome"] == "insufficient_gain" for attempt in recent):
        budget_advice = (
            "\nThe last two verified attempts on this branch missed the advancement threshold. "
            "Choose stop unless the evidence supports a specific untried change worth another "
            "evaluation on an eligible branch. If continuing, explain what the last two attempts "
            "left untested in the existing why field."
        )
    rule = ("You may choose restructure only for a structural limit supported by code or "
            "measurements that existing branches cannot resolve. Supply structure (distinct "
            "new form), limit (specific evidence), and mechanism (how it removes the limit)."
            if can_restructure else "Only local, joint or stop are available in this stage.")
    return f"""
Shared hardware stage: {stage}. Current branch: {active}.
Choose one branch for this stage. Stay on the current branch unless another has
a concrete stage-specific advantage worth the cost. Never switch just to try
an unvisited branch. Stages are not replayed. Stop if no opportunity warrants
generation. Include branch ID, potential (high/medium/low), direction and why
(evidence and validation cost) in the same diagnosis. {rule}{budget_advice}
Branch evidence:
{cards}"""
