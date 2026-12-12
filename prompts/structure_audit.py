"""Classify executed algorithm changes after a successful correctness check."""
import json
import re

from utils.kernel_io import extract_json


def executions(trace):
    return re.findall(r"^(.+): [\d.eE+-]+ launches(?:/forward)?,", trace, re.M)


def compare_forms(before, after, call_llm, directory, log_path, step):
    if before.kernel.code.strip() == after.kernel.code.strip():
        return {"relation": "same", "reason": "identical source"}
    evidence = []
    for candidate in (before, after):
        kernels = executions(getattr(candidate, "audit_trace", "") or candidate.ncu_block)
        if not kernels:
            return {"relation": "unknown", "reason": "missing runtime kernel trace"}
        evidence.append({"source": candidate.kernel.code, "executed_kernels": kernels,
                         "input_specs": (candidate.kernel.metrics or {}).get("input_specs"),
                         "model_init_args": (candidate.kernel.metrics or {}).get("model_init_args")})
    prompt = """Compare these two verified GPU implementations at the same input. Identify the
executed decomposition, fusion boundaries, intermediate tensors and reduction strategy.
Use the supplied input shapes to resolve conditional paths. Compare algorithm families at
the level of algebra, division of work across programs, inter-program communication,
and fusion between operations. Replacing an ATen reduction with Triton implementing
the same decomposition is local. Moving a scalar from host to device by itself is local. Packing the same statistics into one buffer, tuning
in-program reduction order or reusing registers within the same decomposition is local.
A rename, launch geometry, tile size or tuning change alone is the same form. Ignore
unused code. Use unknown when the executed path or its relation cannot be established.
Return JSON with relation (same/changed/unknown), before_id and after_id (zero-based
indices of supporting executed kernels), form (short description of the second
implementation) and reason (up to 35 words tying the executed kernels to the source).
""" + json.dumps(evidence)
    directory.mkdir(exist_ok=True)
    (directory / "prompt.txt").write_text(prompt)
    reply = call_llm(prompt, sys_prompt="You audit GPU execution evidence.", log_path=log_path,
                     call_type="structure_audit", round_idx=step)
    (directory / "reply.txt").write_text(reply)
    try:
        data = extract_json(reply)
        if data["relation"] in ("same", "changed", "unknown") and data["reason"].strip() and data["form"].strip():
            for key, item in zip(("before_id", "after_id"), evidence):
                idx = data[key]
                ids = idx if isinstance(idx, list) else [idx]
                if not ids or any(type(i) is not int or not 0 <= i < len(item["executed_kernels"]) for i in ids):
                    raise ValueError("invalid evidence index")
            return {k: data[k] for k in ("relation", "before_id", "after_id", "form", "reason")}
    except (ValueError, TypeError, KeyError, AttributeError):
        pass
    return {"relation": "unknown", "reason": "inconclusive audit"}
