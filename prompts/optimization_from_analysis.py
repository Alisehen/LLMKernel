#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Prompt builder for generating optimized kernel based on algorithm analysis results.

This is used in the hybrid strategy: after analyzing a sub-1.0 seed, we generate
an optimized kernel based on the identified bottleneck and optimization strategy.
"""

from string import Template
from textwrap import dedent

if __package__:
    from .level_guidance import FORWARD_CONTRACT, TRITON_RULES
else:
    from level_guidance import FORWARD_CONTRACT, TRITON_RULES

__all__ = ["build_optimization_from_analysis_prompt"]

optimization_from_analysis_tmpl = Template(
    dedent(
        """You are optimizing a Triton kernel based on algorithmic analysis.

Target GPU: $gpu_name

# PyTorch Reference (Target Behavior)

```python
$pytorch_reference
```

**CRITICAL**: Study the PyTorch code carefully to understand:
- What does `forward()` return? (full output sequence vs final hidden state only)
- What is the computational pattern?
- What are the input/output shapes?

Your optimized kernel MUST match this exact behavior.

---

# Analysis Results

**Bottleneck**: $bottleneck

**Optimization Strategy**: $optimization_method

**Implementation Plan**: $modification_plan

**Expected Speedup**: $expected_speedup

---

# Current Kernel (needs optimization)

```python
$current_kernel
```

---

# Your Task

Implement the optimization strategy above. Focus on the specific bottleneck identified.

## Key Requirements

1. **Preserve correctness**: Maintain the same input/output behavior
2. Apply the plan where it preserves the reference behavior and forward contract.
3. For recurrent models, preserve gate order, sequence layout and state dependencies.
   Consider batched input projections and persistent recurrence when synchronization is safe.

4. **Output format**:
   - Imports: `import torch, torch.nn as nn, triton, triton.language as tl`
   - `@triton.jit` kernel(s)
   - Wrapper function(s)
   - `class ModelNew(nn.Module)` — REQUIRED
   - NO testing code, NO `if __name__ == "__main__"`

---

Generate the optimized kernel now. Output ONLY the complete Python code.
"""
    )
)

def build_optimization_from_analysis_prompt(
    *,
    bottleneck: str,
    optimization_method: str,
    modification_plan: str,
    expected_speedup: str,
    current_kernel: str,
    pytorch_reference: str,
    gpu_name: str = "unspecified",
) -> str:
    """Build prompt for generating optimized kernel from analysis results.

    Args:
        bottleneck: Identified performance bottleneck (from algorithm analysis)
        optimization_method: Recommended optimization strategy (from algorithm analysis)
        modification_plan: Step-by-step implementation plan (from algorithm analysis)
        expected_speedup: Expected performance improvement (from algorithm analysis)
        current_kernel: Current kernel code that needs optimization
        pytorch_reference: PyTorch reference code to understand target behavior
        gpu_name: Target device for the implementation

    Returns:
        Complete prompt string for LLM
    """
    prompt = optimization_from_analysis_tmpl.substitute(
        gpu_name=gpu_name,
        bottleneck=bottleneck,
        optimization_method=optimization_method,
        modification_plan=modification_plan,
        expected_speedup=expected_speedup,
        current_kernel=current_kernel.strip(),
        pytorch_reference=pytorch_reference.strip(),
    )

    return FORWARD_CONTRACT + TRITON_RULES + prompt


# -----------------------------------------------------------------------------
# CLI for testing
# -----------------------------------------------------------------------------

if __name__ == "__main__":
    import argparse
    from pathlib import Path

    parser = argparse.ArgumentParser(description="Build optimization prompt from analysis")
    parser.add_argument("--kernel", required=True, help="Path to current kernel code")
    parser.add_argument("-o", "--out", help="Save prompt to file")

    args = parser.parse_args()

    kernel_code = Path(args.kernel).read_text()

    # Example analysis results
    prompt = build_optimization_from_analysis_prompt(
        bottleneck="Launching 64 separate kernels for GRU time steps causes severe overhead",
        optimization_method="Fuse all time steps into a single persistent kernel",
        modification_plan="1) Create single kernel with time-loop inside; 2) Use shared memory for h_t state; 3) Launch once for entire sequence",
        expected_speedup="800-1000%",
        current_kernel=kernel_code,
    )

    if args.out:
        Path(args.out).write_text(prompt)
        print(f"Prompt saved to {args.out}")
    else:
        print(prompt)
