#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Simplified benchmark script for NCU profiling.
Only runs the test kernel without correctness checking.
"""

import sys
import argparse
from pathlib import Path
import importlib.util

import torch


def load_module(path: Path, name: str):
    """Dynamically load a Python module"""
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("reference", type=Path)
    parser.add_argument("candidate", type=Path)
    parser.add_argument("--device", type=int, default=0)
    parser.add_argument("--warmup", type=int, default=5)
    parser.add_argument("--repeat", type=int, default=20)
    parser.add_argument("--tol", type=float, default=1e-3)
    parser.add_argument("--dump", type=str, default=None)
    parser.add_argument("--capture-range", action="store_true")
    args = parser.parse_args()

    torch.backends.cudnn.enabled = False
    device = torch.device(f"cuda:{args.device}")

    # Load reference and get inputs
    ref_mod = load_module(args.reference, "ref_module")
    get_inputs = getattr(ref_mod, "get_inputs", None)
    if get_inputs is None:
        raise RuntimeError("Reference must define get_inputs()")

    torch.manual_seed(100)
    inputs = get_inputs()
    if not isinstance(inputs, (list, tuple)):
        inputs = [inputs]

    # Get init inputs (for models that require __init__ parameters)
    get_init_inputs = getattr(ref_mod, "get_init_inputs", None)
    init_inputs = get_init_inputs() if get_init_inputs is not None else []
    if not isinstance(init_inputs, (dict, list, tuple)):
        init_inputs = [init_inputs]

    # Load test kernel
    test_mod = load_module(args.candidate, "test_module")
    ModelNew = getattr(test_mod, "ModelNew", None)
    if ModelNew is None:
        raise RuntimeError("Candidate must define class ModelNew")

    # Create model and move to device
    # Use init_inputs if ModelNew requires __init__ parameters
    torch.manual_seed(100)
    model = ModelNew(**init_inputs) if isinstance(init_inputs, dict) else ModelNew(*init_inputs)
    model.to(device).eval()
    inputs = [x.to(device) if isinstance(x, torch.Tensor) else x for x in inputs]

    with torch.inference_mode():
        # Warmup
        for _ in range(args.warmup):
            model(*inputs)
        if device.type == "cuda":
            torch.cuda.synchronize(device)

        if args.capture_range:
            torch.cuda.cudart().cudaProfilerStart()

        # Run for profiling (NCU will capture kernels during this)
        for _ in range(args.repeat):
            model(*inputs)
        if device.type == "cuda":
            torch.cuda.synchronize(device)

        if args.capture_range:
            torch.cuda.cudart().cudaProfilerStop()

    print(f"[bench] Completed {args.repeat} iterations successfully")

if __name__ == "__main__":
    main()
