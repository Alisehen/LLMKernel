# main.py
from __future__ import annotations
import subprocess
import argparse
import difflib
from prompts.branch_search import (algorithm_forms, schedule, implementation_evidence,
                                   search_options, SEED_DECISION, seed_decision)
from prompts.seed_templates import CONV_SKETCHES, GEMM, MM_SKETCHES, REDUCTION, select_template
from prompts.structure_audit import compare_forms, executions
from prompts.inner import diagnosis, parse_plan, scope_instruction
import re
import time
import json
from math import isfinite
from statistics import mean
import csv
from concurrent.futures import ThreadPoolExecutor
from threading import Lock
from contextlib import closing, redirect_stdout, redirect_stderr
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Optional, List, Dict, Any
from run_nsys import profile_nsys
from run_ncu import profile_bench, load_ncu_metrics, metrics_to_prompt
import matplotlib
matplotlib.use("Agg")  # headless save
import matplotlib.pyplot as plt

from agents.query_server import query_server
from prompts.generate_custom_cuda import build_seed_prompt, default_system_prompt, MODEL_SINGLE, MODEL_FUSION, MODEL_NETWORK
from utils.compile_and_run import compare_and_bench
from utils.kernel_io import extract_code_block, save_kernel_code, extract_json, extract_cuda_kernel_names
from scripts.individual import KernelIndividual  # adjust path if needed
from prompts.error import build_error_prompt
from prompts.optimization import build_optimization_prompt
from prompts.judger_optimization import build_judger_optimization_prompts
from prompts.algorithm_analysis import build_algorithm_analysis_prompt
from prompts.optimization_from_analysis import build_optimization_from_analysis_prompt
_INVOCATION_SPLITTER = "Invoked with:"


# ---------------------- Candidate Data Structure -----------------
@dataclass
class BeamCandidate:
    """A kernel candidate holding kernel code and its evaluation results."""
    kernel: Any  # KernelIndividual
    score: float = float("-inf")
    metrics_df: Any = None  # pandas DataFrame with NCU metrics
    ncu_block: str = ""  # NCU metrics formatted for prompt
    runnable: bool = False

    structure: str = ""
    audit_trace: str = ""
    measured_change: dict = field(default_factory=dict)

    def __lt__(self, other):
        """For sorting: higher score = better."""
        return self.score < other.score

def _sanitize_error_message(exc: Exception) -> str:
    """Strip pybind's large‑tensor printouts and keep only the key error text."""
    msg = str(exc)
    if _INVOCATION_SPLITTER in msg:
        msg = msg.split(_INVOCATION_SPLITTER, 1)[0].rstrip()
    return msg

def is_persistent_kernel(kernel_code: str) -> bool:
    """
    Detect persistent kernel patterns (e.g., RNN/GRU/LSTM with time loop inside kernel).
    Returns True if the kernel appears to be a persistent kernel that should skip 3-stage optimization.
    """
    patterns = [
        # Time loop patterns
        r'for\s+t\s+in\s+range\s*\(',  # Match any: for t in range(...)
        r'for\s+\w+\s+in\s+range\s*\([^)]*[Tt]ime',
        r'for\s+\w+\s+in\s+range\s*\([^)]*seq_len',
        # Loop-carried state dependencies
        r'h_t\s*=.*h_t',
        r'h_state.*=.*h_state',
        r'h_prev.*=.*h_',
        r'c_t\s*=.*c_t',  # LSTM cell state
        # RNN-specific kernel names
        r'def\s+\w*[gG][rR][uU]\w*_kernel',
        r'def\s+\w*[lL][sS][tT][mM]\w*_kernel',
        r'def\s+\w*[rR][nN][nN]\w*_kernel',
        r'def\s+\w*persistent\w*_kernel',
    ]

    # Count matching patterns
    matches = sum(1 for p in patterns if re.search(p, kernel_code, re.IGNORECASE))

    # Consider it persistent if at least 2 patterns match
    return matches >= 2

# ------------------------- CLI -------------------------
def _build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser("Single-LLM self-iterative kernel generation/optimization")
    p.add_argument(
        "arch_py",
        type=Path,
        help="Path to a single task .py file OR a directory containing many tasks (.py)",
    )
    p.add_argument("--gpu", default="Quadro RTX 6000", help="GPU name in prompt spec")
    p.add_argument("--server_type", default="local", help="LLM provider (local, openai, deepseek, vllm, etc.)")
    p.add_argument("--server_address", default="localhost", help="LLM server address (for vllm/sglang)")
    p.add_argument("--server_port", type=int, default=8000, help="LLM server port (for vllm/sglang)")
    p.add_argument("--model_name", default="deepseek", help="LLM model")
    p.add_argument("--round", "-G", type=int, default=10, help="Number of generations per task")
    p.add_argument("--work_dir", type=Path, default=Path("run"), help="Output root directory")
    p.add_argument("--device", type=int, default=0, help="CUDA device index for benchmarking")
    p.add_argument("--warmup", type=int, default=2, help="Warm-up iterations")
    p.add_argument("--repeat", type=int, default=2, help="Timed iterations per benchmark")
    p.add_argument("--tol", type=float, default=1, help="Absolute tolerance for accuracy check")
    p.add_argument("--rtol", type=float, default=1, help="Relative tolerance")
    p.add_argument("--max_tokens", type=int, default=16000, help="LLM max new tokens")
    p.add_argument("--temperature", type=float, default=0.2, help="LLM temperature")
    p.add_argument("--top_p", type=float, default=1.0, help="LLM top_p")
    # multi-task controls
    p.add_argument("--first_n", "--num_tasks", type=int, default=0, help="When arch_py is a directory, take the first N tasks (sorted)")
    p.add_argument("--start_idx", type=int, default=0, help="Start file number prefix for task selection (inclusive). E.g., --start_idx=30 selects files starting with 30_xxx.py")
    p.add_argument("--end_idx", type=int, default=0, help="End file number prefix for task selection (inclusive). 0 means no upper limit. E.g., --end_idx=40 includes 40_xxx.py")
    p.add_argument("--task_ids", type=int, nargs="+", metavar="ID",
                   help="Run these numbered tasks from one level directory in the given order")

    p.add_argument("--subproc_id", type=int, default=0, help="Identifier for sub-process (e.g., when running multiple in parallel)")

    # Multi-stage optimization parameters
    p.add_argument("--num_steps", type=int, default=4, help="Number of optimization steps (stages)")
    p.add_argument("--max_repair_attempts", type=int, default=3, help="Max repair attempts per failure")

    p.add_argument("--profiler", choices=("ncu", "nsys", "auto"), default="nsys",
                   help="Hardware feedback (default: nsys for all levels); auto falls back to nsys on counter denial")
    p.add_argument("--inner_hco", action="store_true", help="Use adaptive single-branch hardware refinement")
    p.add_argument("--branch_hco", action="store_true",
                   help=argparse.SUPPRESS)
    p.add_argument("--no_joint_tuning", dest="joint_tuning", action="store_false",
                   help="Restrict ordinary branch-HCO plans to the current hardware dimension")
    p.add_argument("--no_restructure", dest="restructure", action="store_false",
                   help="Disable structural changes during branch-HCO hardware refinement")
    routing = p.add_mutually_exclusive_group()
    routing.add_argument("--branch_switch", action="store_const", dest="branch_policy", const="full",
                         help="Allow EGG 2.0 to expand the other initial branch")
    routing.add_argument("--branch_policy", choices=("fixed", "switch", "full", "restructure"),
                   help="Explicit policy: fixed, switch only, switch plus restructure (full), or restructure only")
    p.set_defaults(branch_policy="restructure")
    p.add_argument("--tuning_seconds", type=float, default=300,
                   help="Shared wall seconds for branch hardware candidate benchmarks, including repairs")
    p.add_argument("--inner_min_gain", type=float, default=0.02,
                   help="Minimum fractional latency reduction for an inner update")

    # Seed generation parameter
    p.add_argument("--num_seeds", type=int, default=2, help="Seed limit (default two)")

    p.add_argument("--no_adaptive_seeds", action="store_true",
                   help="Generate both seeds in parallel without a Profile Agent decision")
    p.add_argument("--no_early_stop", action="store_true",
                   help="Disable voluntary stopping during branch hardware tuning")
    p.add_argument("--matched_seed_budget", action="store_true",
                   help="Match EGG 2.0 seed ablations at four seed/algorithm proposal slots, "
                        "with one repair per proposal and the same hardware stages")

    # Legacy spelling accepted for existing experiment scripts.
    p.add_argument("--fusion", action="store_true", help=argparse.SUPPRESS)

    # Model type (level1/2/3)
    p.add_argument("--model", default=MODEL_SINGLE,
                   choices=[MODEL_SINGLE, MODEL_FUSION, MODEL_NETWORK],
                   help="Model type: single (level1), fusion (level2), network (level3)")

    return p


# ---------------------- optimization stages configuration -----------------
# Three-stage progressive optimization strategy (ordered by dependency):
# 1. Grid & Parallel: Configure work distribution across SMs
# 2. Block Tiling: Determine BLOCK_M/N/K (affects all subsequent optimizations)
# 3. Memory & Tuning: Optimize memory access and fine-tune num_stages/num_warps
OPTIMIZATION_STAGES = [
    {"name": "grid_and_parallel", "description": "Optimize grid layout and parallel work distribution across SMs."},
    {"name": "block_tiling", "description": "Tune BLOCK_M/N/K sizes for optimal register/memory balance."},
    {"name": "memory_and_tuning", "description": "Optimize memory access patterns and fine-tune num_stages/num_warps."},
]

# ---------------------- early exit criteria (post-hoc) -----------------
# Post-hoc early stopping: stop optimization if no significant improvement
# for consecutive stages. This replaces the pre-judgment approach which
# was unreliable (predicting whether a stage would help based on metrics).
#
# New approach: Always try optimization, then check if it helped.
# If no improvement for N consecutive stages, stop early.
STAGE_EXIT_CRITERIA = {}  # Disabled: pre-judgment early stop removed

# ---------------------- naming helpers -----------------
def _slugify_tag(text: str, max_len: int = 80) -> str:
    """Collapse a string into a filesystem-friendly slug."""
    slug = re.sub(r"[^A-Za-z0-9_.-]+", "_", text).strip("_")
    slug = re.sub(r"_+", "_", slug)
    if max_len > 0:
        slug = slug[:max_len]
    return slug or "unknown"


def _build_run_tag(server_type: str, model_name: str) -> str:
    server_tag = _slugify_tag(server_type)
    model_tag = _slugify_tag(model_name)
    return f"{server_tag}_{model_tag}"


# ---------------------- small utils --------------------
def _last_n_lines(text: str, n: int = 150) -> str:
    lines = text.splitlines()
    return "\n".join(lines[-n:]) if len(lines) > n else text


def _read_text(path: Path) -> str:
    return path.read_text(encoding="utf-8", errors="ignore")


def _extract_full_cuda_source(text: str) -> str:
    """Extract CUDA source from a Python or markdown-like file.

    Order:
      1) ```cuda ... ``` fenced code
      2) source = \"\"\" ... \"\"\"
      3) fallback: raw text
    """
    m = re.search(r"```cuda\n(.*?)```", text, flags=re.DOTALL | re.IGNORECASE)
    if m:
        return m.group(1).strip()
    m = re.search(r"source\s*=\s*([\"']{3})(.*?)(?:\1)", text, flags=re.DOTALL)
    if m:
        return m.group(2).strip()
    return text.strip()


def _build_history_block(code_dir: Path, keep_last: int = 10) -> str:
    """Collect the CUDA `source` of the most recent *keep_last* kernel files from code_dir."""
    if not code_dir.exists():
        return "## Existing kernels\n(None yet)\n"

    files: List[Path] = sorted(
        list(code_dir.glob("*.py")) + list(code_dir.glob("*.cu")),
        key=lambda p: p.stat().st_mtime,
    )[-keep_last:]

    if not files:
        return "## Existing kernels\n(None yet)\n"

    snippets: List[str] = []
    for idx, p in enumerate(files, 1):
        try:
            cuda_src = _extract_full_cuda_source(_read_text(p))
        except Exception:
            cuda_src = "(failed to read/extract)"
        snippets.append(f"### Kernel {idx} · {p.name}\n```cuda\n{cuda_src}\n```")

    return "## Existing kernels\n" + "\n\n".join(snippets) + "\n"


# ------------------- LLM & eval steps ------------------
def _make_llm_caller(args):

    def call_llm(
        prompt: str,
        sys_prompt: Optional[str] = None,
        log_path: Optional[Path] = None,
        call_type: str = "unknown",
        round_idx: int = -1,
        temperature_override: Optional[float] = None,  # For diversity
    ) -> str:
        sp = default_system_prompt if sys_prompt is None else sys_prompt
        # Use override temperature if provided, otherwise use args.temperature
        temp = temperature_override if temperature_override is not None else args.temperature
        res = query_server(
            prompt=prompt,
            system_prompt=sp,
            server_type=args.server_type,
            model_name=args.model_name,
            max_tokens=min(args.max_tokens, 1024) if call_type == "inner_diagnosis" else args.max_tokens,
            temperature=temp,
            top_p=args.top_p,
            server_address=args.server_address,
            server_port=args.server_port,
            log_path=str(log_path) if log_path else None,
            call_type=call_type,
            round_idx=round_idx,
        )
        if isinstance(res, list):
            return res[0] if res else ""
        return str(res)
    return call_llm


def _llm_to_kernel(
    prompt: str,
    code_dir: Path,
    call_llm,
    io_dir: Path,
    round_idx,
    sys_prompt: Optional[str] = None,   # New: optional system prompt
    log_path: Optional[Path] = None,
    call_type: str = "unknown",
    max_retries: int = 1,  # Retry once on truncation
    temperature_override: Optional[float] = None,  # For diversity
) -> KernelIndividual:
    """LLM → code → save → KernelIndividual (no evaluation)."""

    for retry_idx in range(max_retries + 1):
        # Modify prompt on retry to encourage conciseness
        current_prompt = prompt
        if retry_idx > 0:
            print(f"⚠️  Retry {retry_idx}/{max_retries}: Using concise prompt to avoid truncation...")
            concise_instruction = "\n**CRITICAL: Output Length Limit**\nYour previous response was truncated. Generate a CONCISE implementation with minimal comments.\n\n"
            current_prompt = concise_instruction + prompt

        raw = call_llm(
            current_prompt,
            sys_prompt=sys_prompt,
            log_path=log_path,
            call_type=f"{call_type}_retry{retry_idx}" if retry_idx > 0 else call_type,
            round_idx=round_idx * 100 + retry_idx,
            temperature_override=temperature_override,
        )

        reply_file = io_dir / f"{round_idx}_raw_reply_retry{retry_idx}.txt"
        reply_file.write_text(raw, encoding="utf-8")

        # Check if output indicates truncation
        is_truncated = "Warning: Output truncated due to max_tokens limit" in raw

        try:
            code = extract_code_block(raw) or raw  # fallback
            # If we got valid code, break out of retry loop
            if not is_truncated:
                break
            elif retry_idx < max_retries:
                print(f"⚠️  Output truncated, retrying with concise prompt...")
                continue
        except RuntimeError as e:
            if "No ``` code block found" in str(e) and retry_idx < max_retries:
                print(f"⚠️  Failed to extract code (attempt {retry_idx + 1}/{max_retries + 1})")
                continue
            else:
                # Last retry failed or different error
                raise

    path = save_kernel_code(code, code_dir)
    ind = KernelIndividual(code)
    ind.code_path = path  # type: ignore[attr-defined]
    return ind

# ================== Top-level worker: MUST live at module top level, not inside another function ==================
def _bench_worker_entry(test_py: str,
                        ref_py: str,
                        device_idx: int,
                        warmup: int,
                        repeat: int,
                        tol: float,
                        rtol: float,
                        conn, seed=100, check_weight_update=False) -> None:
    """
    Subprocess entry: set GPU, call compare_and_bench, and send result or error
    back to the parent via a Pipe. Note: we pass string paths here to avoid
    non-picklable objects.

    NOTE: CUDA_VISIBLE_DEVICES must be set BEFORE this process starts.
    The parent process should pass it via the environment when spawning.
    """
    import torch
    import gc
    from pathlib import Path
    from utils.compile_and_run import CompilationError, AccuracyError

    try:
        if torch.cuda.is_available():
            # device_idx is relative to CUDA_VISIBLE_DEVICES
            # If CUDA_VISIBLE_DEVICES=3, then device_idx=0 refers to GPU 3
            torch.cuda.set_device(device_idx)
            # Clear any CUDA cache from parent process
            torch.cuda.empty_cache()
            gc.collect()

        res = compare_and_bench(
            ref_py=Path(ref_py),
            test_py=Path(test_py),
            device_idx=device_idx,
            warmup=warmup,
            repeat=repeat,
            tol=tol,
            rtol=rtol, seed=seed, check_weight_update=check_weight_update,
        )
        conn.send(("ok", res))
    except Exception as e:
        # Clean the error message if helper is available; otherwise fall back to str(e)
        try:
            cleaned = _sanitize_error_message(e)
            msg = _last_n_lines(cleaned)
        except Exception:
            msg = str(e)

        if isinstance(e, CompilationError):
            err_type = "CompilationError"
        elif isinstance(e, AccuracyError):
            err_type = "AccuracyError"
        else:
            err_type = e.__class__.__name__

        conn.send(("err", {"type": err_type, "message": msg}))
    finally:
        # Clean up CUDA resources and sync before subprocess exits
        if torch.cuda.is_available():
            try:
                torch.cuda.synchronize(device_idx)
                torch.cuda.empty_cache()
                gc.collect()
            except Exception:
                pass
        try:
            conn.close()
        except Exception:
            pass


# ================== Keep original behavior: _bench_and_score (uses spawn + top-level worker) ==================
def _bench_and_score(
    ind: KernelIndividual,
    *,
    ref_py: Path,
    device_idx: int,
    warmup: int,
    repeat: int,
    tol: float,
    rtol: float = 1e-2,
    seed: int = 100,
    phase: str = "seed",
    check_weight_update: bool = False,
    metrics_dir: Path | None = None,
    timeout_s: Optional[float] = None,
    cached_baseline_ms: Optional[float] = None,  # Cached baseline latency (if available)
) -> Optional[float]:
    """
    Benchmark and update the individual's metrics/score; on exception, fill in
    failure info and save metrics (if a directory is provided).
    Same functionality as the original version, but runs compare_and_bench in a
    **spawned subprocess** to isolate the CUDA context.

    Args:
        cached_baseline_ms: If provided, use this cached PyTorch baseline latency instead
                           of the one from current benchmark. This improves consistency.

    Returns:
        The PyTorch baseline latency (avg ms) if this was the first run, None otherwise.
        This allows caching the baseline for subsequent stages.
    """
    import os
    from multiprocessing import get_context

    # IMPORTANT: Do NOT import torch or call any CUDA functions here!
    # Doing so will initialize CUDA context BEFORE we set CUDA_VISIBLE_DEVICES,
    # which will lock the GPU to the wrong device.

    ctx = get_context("spawn")
    parent_conn, child_conn = ctx.Pipe(duplex=False)

    # Prepare environment for subprocess: set CUDA_VISIBLE_DEVICES
    # This MUST be set before the subprocess starts to take effect
    env = os.environ.copy()
    env["CUDA_VISIBLE_DEVICES"] = str(device_idx)

    # Only pass picklable arguments (e.g., string paths)
    # Note: multiprocessing.Process doesn't support env parameter directly,
    # so we need to use a wrapper or modify the global environment temporarily
    # The best approach is to set it globally before spawning
    old_cuda_visible = os.environ.get("CUDA_VISIBLE_DEVICES")
    os.environ["CUDA_VISIBLE_DEVICES"] = str(device_idx)

    try:
        p = ctx.Process(
            target=_bench_worker_entry,
            args=(
                str(ind.code_path),  # type: ignore[attr-defined]
                str(ref_py),
                0,  # After setting CUDA_VISIBLE_DEVICES, device index is always 0
                warmup,
                repeat,
                tol,
                rtol,
                child_conn, seed, check_weight_update,
            ),
        )
        p.start()
    finally:
        # Restore original CUDA_VISIBLE_DEVICES
        if old_cuda_visible is None:
            os.environ.pop("CUDA_VISIBLE_DEVICES", None)
        else:
            os.environ["CUDA_VISIBLE_DEVICES"] = old_cuda_visible
    # Parent does not use the child end
    try:
        child_conn.close()
    except Exception:
        pass

    # Wait for child and receive the payload
    try:
        if parent_conn.poll(timeout_s):
            payload = parent_conn.recv()
        else:
            p.kill()
            payload = ("err", {"type": "Timeout", "message": "Hardware tuning budget exhausted"})
    except (EOFError, BrokenPipeError) as e:
        payload = ("err", {"type": "ProcessCrashed", "message": str(e)})
    finally:
        p.join()
    try:
        parent_conn.close()
    except Exception:
        pass

    # —— Update metrics/score based on child payload (same logic as before) ——
    returned_baseline_ms = None  # To cache for future runs

    # Handle case where payload is None (child crashed without sending data)
    if payload is None:
        payload = ("err", {"error_type": "ProcessCrashed", "message": "Child process crashed without sending results"})

    if isinstance(payload, tuple) and len(payload) == 2 and payload[0] in ("ok", "err"):
        tag, data = payload
        if tag == "ok":
            metrics = data
            metrics["runnable"] = True
            metrics["phase"] = phase

            # Use cached baseline if provided, otherwise use current benchmark result
            if cached_baseline_ms is not None:
                baseline_ms = cached_baseline_ms
                metrics["pytorch_baseline_ms"] = baseline_ms  # Record which baseline was used
            else:
                baseline_ms = metrics["ref_latency_ms"]["avg"]
                returned_baseline_ms = baseline_ms  # Return for caching

            speedup = baseline_ms / max(1e-9, metrics["test_latency_ms"]["avg"])
            metrics["score"] = speedup

            ind.metrics = metrics
            ind.score = speedup
            print(f"[{phase}] score={speedup:.4f} (baseline={baseline_ms:.4f}ms)")

        else:
            err_type = "RuntimeError"
            message = data
            if isinstance(data, dict):
                err_type = data.get("type", err_type) or err_type
                message = data.get("message", message)

            if not isinstance(message, str):
                message = str(message)

            print(f"\033[91mTest Error ({err_type}):\033[0m {message}")
            ind.metrics = {
                "runnable": False,
                "phase": phase,
                "error_type": err_type,
                "message": message,
            }
            ind.score = float("-inf")
            print(f"[{phase}] failed. See metrics.message for details.")
    else:
        # Subprocess exited unexpectedly with no payload
        ind.metrics = {
            "runnable": False,
            "phase": phase,
            "error_type": "SubprocessCrashed",
            "message": "subprocess exited unexpectedly (no payload received)",
        }
        ind.score = float("-inf")
        print(f"[{phase}] failed. Subprocess crashed.")

    # —— As before: try to save metrics regardless of success/failure —— 
    if metrics_dir is not None:
        try:
            saved = ind.save_metrics(metrics_dir)
            print(f"[{phase}] metrics saved to: {saved}")
        except Exception as save_exc:
            print(f"[{phase}] WARNING: failed to save metrics: {save_exc}")

    # NOTE: Do NOT clean up CUDA in parent process!
    # Importing torch here will initialize CUDA on the wrong device.
    # Let the subprocess handle all CUDA operations.

    return returned_baseline_ms  # Return baseline for caching (None if failed or cached was used)


def _should_skip_stage(stage_name: str, metrics_df) -> tuple[bool, str]:
    """
    Check if optimization stage should be skipped based on current NCU metrics.

    Args:
        stage_name: Name of the optimization stage
        metrics_df: pandas DataFrame with NCU profiling metrics

    Returns:
        (should_skip, reason): Tuple of bool and descriptive string
    """
    # Check if stage has exit criteria defined
    if stage_name not in STAGE_EXIT_CRITERIA:
        return (False, "")

    criteria = STAGE_EXIT_CRITERIA[stage_name]
    metric_names = criteria["metrics"]
    thresholds = criteria["thresholds"]
    comparisons = criteria.get("comparisons", [">="] * len(metric_names))  # Default to ">="
    operator = criteria.get("operator", "and")
    description = criteria.get("description", "")

    # Empty metrics -> don't skip
    if metrics_df is None or metrics_df.empty:
        return (False, "")

    # Check each metric-threshold pair
    conditions_met = []
    metric_values = []

    for metric_name, threshold, comparison in zip(metric_names, thresholds, comparisons):
        if metric_name not in metrics_df.columns:
            # Metric not available -> condition not met
            conditions_met.append(False)
            metric_values.append(f"{metric_name}=N/A")
            continue

        # Get the metric value (use first row if multiple kernels)
        value = metrics_df[metric_name].iloc[0]

        # Check if value is numeric and meets threshold
        try:
            value_float = float(value)

            # Apply comparison operator
            if comparison == ">=":
                met = value_float >= threshold
                symbol = ">="
            elif comparison == "<=":
                met = value_float <= threshold
                symbol = "<="
            elif comparison == ">":
                met = value_float > threshold
                symbol = ">"
            elif comparison == "<":
                met = value_float < threshold
                symbol = "<"
            else:
                met = value_float >= threshold  # Default fallback
                symbol = ">="

            conditions_met.append(met)
            metric_values.append(f"{metric_name}={value_float:.2f}% ({symbol}{threshold})")
        except (ValueError, TypeError):
            conditions_met.append(False)
            metric_values.append(f"{metric_name}=invalid")

    # Evaluate based on operator
    if operator == "and":
        should_skip = all(conditions_met)
    elif operator == "or":
        should_skip = any(conditions_met)
    else:
        should_skip = False

    if should_skip:
        metrics_str = ", ".join(metric_values)
        reason = f"{description} [{metrics_str}]"
        return (True, reason)

    return (False, "")


# ---------------------- Helper Functions -------------------
def _profile_kernel(
    kernel: Any,
    test_kernel_path: Path,
    bench_script: str,
    task_path: Path,
    device_idx: int,
    model_type: str,
    proc_id: int,
    args, profile_dir: Path,
) -> tuple[Any, str]:
    """Profile a kernel with NCU and return (metrics_df, metrics_block)."""
    # Write kernel to test file
    with open(test_kernel_path, "w") as f:
        f.write(kernel.code)

    def timeline():
        try:
            return None, profile_nsys(test_kernel_path, task_path, device_idx, profile_dir,
                                      latency_ms=kernel.metrics.get("test_latency_ms", {}).get("avg"))
        except Exception as exc:
            print(f"[nsys] {exc}")
            return None, "Nsight Systems trace unavailable; use code and measured latency."

    if args.profiler == "nsys":
        return timeline()
    if device_idx in getattr(args, "_denied_ncu_devices", set()):
        return timeline() if args.profiler == "auto" else (None, "No NCU metrics available")

    kernel_names = extract_cuda_kernel_names(test_kernel_path)

    metrics_block = "No NCU metrics available"
    metrics_df = None

    try:
        csv_path = profile_bench(
            bench_py=bench_script, auto_sudo=False,
            out_csv=f"ncu_temp_{proc_id}.csv",
            device_idx=device_idx,
            ref_file=str(task_path),
            test_file=str(test_kernel_path),  # 使用完整路径而不是文件名
        )
        metrics_df = load_ncu_metrics(
            csv_path, extra_keep=("Kernel Name",),
            name_list=kernel_names, select="last"
        )
        metrics_block = metrics_to_prompt(metrics_df)
    except PermissionError:
        args._denied_ncu_devices = getattr(args, "_denied_ncu_devices", set()) | {device_idx}
        print("[ncu] Counter access denied; skipping further NCU attempts on this device.")
        if args.profiler == "auto":
            return timeline()
    except Exception as e:
        print(f"\033[93mWarning: NCU profiling failed: {e}\033[0m")

    return metrics_df, metrics_block


def _optimize_stage_single(
    base_kernel: Any,
    stage_idx: int,
    stage_name: str,
    stage_description: str,
    ncu_block: str,
    args,
    call_llm,
    code_dir: Path,
    io_dir: Path,
    log_path: Path,
    stage_round: int,
    temperature: Optional[float] = None,
    beam_idx: int = 0,
) -> Any:
    """Generate a single optimized kernel for a stage.

    Args:
        base_kernel: The kernel to optimize from
        stage_idx: Stage index (0-3)
        stage_name: Stage name
        stage_description: Stage description
        ncu_block: NCU metrics formatted as string
        args: CLI arguments
        call_llm: LLM caller function
        code_dir: Directory to save kernel code
        io_dir: Directory to save prompts/responses
        log_path: Path to usage log
        stage_round: Current round number
        temperature: Temperature override for LLM (for diversity)
        beam_idx: Candidate index (for logging)

    Returns:
        KernelIndividual: The optimized kernel (not yet benchmarked)
    """
    opt_prompt = build_optimization_prompt(
        arch_path=base_kernel.code_path,
        gpu_name=args.gpu,
        ncu_metrics=ncu_block,
        stage_name=stage_name,
        stage_description=stage_description,
        model=args.model,
    )

    # Save prompt with candidate index
    suffix = f"_cand{beam_idx}" if beam_idx > 0 else ""
    prompt_file = io_dir / f"stage{stage_idx + 1}_{stage_name}{suffix}_prompt.txt"
    prompt_file.write_text(opt_prompt, encoding="utf-8")

    call_type = f"stage{stage_idx + 1}_{stage_name}"
    if beam_idx > 0:
        call_type += f"_cand{beam_idx}"

    kernel = _llm_to_kernel(
        opt_prompt, code_dir, call_llm, io_dir, stage_round,
        log_path=log_path, call_type=call_type,
        temperature_override=temperature,
    )

    return kernel


def _paired_winner(samples, means, incumbent):
    if incumbent not in means:
        return min(means, key=means.get) if means else None
    eligible = [role for role in means if role == incumbent or
                all(new < old for new, old in zip(samples[role], samples[incumbent]))]
    return min(eligible, key=means.get)


def _select_inner_final(current, fastest, task_path, args, eval_dir, baseline_ms, stats, finalists=None):
    finalists = finalists or {"current": current, "fastest": fastest}
    report = {"paths": {name: str(c.kernel.code_path) for name, c in finalists.items()},
              "batches": [], "mean_ms": {}}
    stats["final_selection"] = report
    if len(set(report["paths"].values())) == 1:
        role = next(iter(finalists))
        report.update(winner=role, reason="same_candidate")
        return finalists[role]

    review_roles = set(stats.get("unclassified_finalists", {}))
    report["unclassified_roles"] = sorted(review_roles)
    samples = {role: [] for role in finalists}
    # ABBA across four held-out seeds, with identical inputs within each batch.
    for seed, reverse in ((101, False), (102, True), (103, True), (104, False)):
        for role in (reversed(finalists) if reverse else finalists):
            kernel = finalists[role].kernel
            probe = KernelIndividual(kernel.code)
            probe.code_path = kernel.code_path
            _bench_and_score(probe, ref_py=task_path, device_idx=args.device,
                             warmup=args.warmup, repeat=args.repeat, tol=args.tol, rtol=args.rtol,
                             check_weight_update=role in review_roles,
                             seed=seed, phase=f"inner_final_{role}_{seed}", metrics_dir=eval_dir,
                             cached_baseline_ms=baseline_ms)
            metrics = probe.metrics
            latency = metrics.get("test_latency_ms", {}).get("avg")
            valid = (metrics.get("runnable") and latency is not None
                     and isfinite(latency) and latency > 0)
            if role in review_roles:
                valid = (valid and metrics.get("max_abs_err", -1) >= 0
                         and metrics.get("weight_update_check") in ("passed", "no_parameters"))
            row = {"role": role, "seed": seed, "ms": latency if valid else None,
                   "max_abs_err": metrics.get("max_abs_err"), "verified": valid}
            if role in review_roles:
                row["weight_update_check"] = metrics.get("weight_update_check", "not_verified")
            if valid:
                samples[role].append(latency)
            else:
                row["error"] = metrics.get("message", "Unverified result or invalid timing")
            report["batches"].append(row)

    means = {role: mean(times) for role, times in samples.items() if len(times) == 4}
    report["mean_ms"] = means
    incumbent_role = next(iter(finalists))
    winner = _paired_winner(samples, means, incumbent_role)
    report.update(winner=winner, incumbent=incumbent_role, reason="paired_retest",
                  winner_structure_unconfirmed=winner in review_roles)
    (eval_dir / "inner_final_selection.json").write_text(json.dumps(report, indent=2))
    if winner is None:
        raise RuntimeError("No HCO finalist passed all final verification batches")
    selected = finalists[winner]
    reference_ms = baseline_ms or selected.kernel.metrics["ref_latency_ms"]["avg"]
    selected.score = selected.kernel.score = reference_ms / means[winner]
    selected.kernel.metrics.update(final_latency_ms=means[winner], score=selected.score)
    return selected


def _edit_excerpt(diff_lines):
    """Sample edited source lines for diagnosis without inferring runtime behavior."""
    excerpt = {}
    for sign, label in (("-", "removed"), ("+", "added")):
        lines = [line[1:].strip() for line in diff_lines[2:] if line.startswith(sign)]
        lines = list(dict.fromkeys(line for line in lines if line and not line.startswith("#")))
        # Prefer kernel operations and launch settings over incidental wrapper changes.
        relevant = [line for line in lines if re.search(
            r"tl\.|torch\.|num_warps|num_stages|BLOCK|TILE|SPLIT|\.contiguous\(|\.sum\(", line)]
        if lines:
            excerpt[label] = " | ".join((relevant or lines)[:2])[:120]
    return excerpt


@dataclass
class SearchBranch:
    """Search state for one algorithm form across shared hardware stages."""
    current: BeamCandidate
    fastest: BeamCandidate
    history: list = field(default_factory=list)
    archived: bool = False


def _initial_branches(pool):
    branches = {}
    labels = set()
    for candidate in sorted(pool, key=lambda c: c.kernel.metrics["test_latency_ms"]["avg"]):
        label = " ".join(candidate.structure.lower().split()) or candidate.kernel.code
        if label in labels or any(b.current.kernel.code == candidate.kernel.code for b in branches.values()):
            continue
        branches[f"B{len(branches)}"] = SearchBranch(candidate, candidate)
        labels.add(label)
        if len(branches) == 2:
            break
    return branches


def _branch_finalists(branches):
    finalists = {}
    paths = set()
    for key, branch in branches.items():
        for role, candidate in (("best", branch.fastest), ("current", branch.current)):
            if candidate.kernel.code_path not in paths:
                finalists[f"{key}_{role}"] = candidate
                paths.add(candidate.kernel.code_path)
    return finalists


def _measured_case(metrics):
    case = {key: metrics[key] for key in ("input_specs", "model_init_args", "model_init_kwargs")
            if metrics.get(key) is not None}
    return json.dumps(case) if case else "unavailable"


def _refine_inner(candidate, task_path, args, call_llm, code_dir, eval_dir, io_dir,
                  log_path, baseline_ms, bench_script, proc_id, scores, err_flags, stats, pool=None):
    """Run adaptive refinement or spend a shared sequence of stages across a candidate pool."""
    fastest = candidate
    history = []
    branches = _initial_branches(pool) if pool else {}
    active = "B0"
    restructure_used = False
    review_only = {}
    spent = 0.0
    if branches:
        stats["initial_branches"] = {key: {"structure": b.current.structure, "code": str(b.current.kernel.code_path),
                                            "ms": b.current.kernel.metrics["test_latency_ms"]["avg"]}
                                     for key, b in branches.items()}
    stats["stop_reason"] = "step_limit"
    trace = eval_dir / "inner_trace.jsonl"

    def record(event):
        summary = {"step": event["step"], "direction": (event.get("plan") or {}).get("direction", "")[:180],
                   "outcome": event["outcome"], "correctness": event.get("correctness", "unverified")}
        summary["dimensions"] = (event.get("plan") or {}).get("dimensions", [])
        summary["parent"] = Path(event["parent"]).parent.name + "/" + Path(event["parent"]).name
        if event.get("candidate"):
            summary["candidate"] = Path(event["candidate"]).parent.name + "/" + Path(event["candidate"]).name
        audit = event.get("structure_audit")
        if audit:
            summary["executed_structure"] = audit["relation"]
            summary["audit_observation"] = audit["reason"][:280]
            if audit["relation"] != "same":
                summary["isolated_tuning_effect"] = "unknown"
        if "edit_excerpt" in event:
            summary["edit_excerpt"] = event["edit_excerpt"]
        if summary["correctness"] == "passed" and event["parent_ms"] > 0:
            summary["latency_delta_pct"] = round(100 * (event["candidate_ms"] / event["parent_ms"] - 1), 3)
        if event.get("error"):
            summary["error"] = event["error"].strip().splitlines()[-1][:160] if event["error"].strip() else "unknown"
        if event.get("repair_trigger"):
            summary["repair_trigger"] = event["repair_trigger"]
        if branches:
            event["restructure_used"] = restructure_used
        event["history_summary"] = summary
        history.append(summary)
        with trace.open("a", encoding="utf-8") as out:
            out.write(json.dumps(event, ensure_ascii=False) + "\n")

    policy = getattr(args, "branch_policy", "restructure")
    steps = min(args.num_steps, len(OPTIMIZATION_STAGES)) if branches else args.num_steps
    allow_stop = stats.get("early_stop", False)
    incumbent = candidate
    for step in range(1, steps + 1):
        stage = OPTIMIZATION_STAGES[step - 1] if branches else None
        if branches:
            if spent >= args.tuning_seconds:
                stats["stop_reason"] = "tuning_budget"
                break
            branch = branches[active]
            candidate, fastest, history = branch.current, branch.fastest, branch.history
        incumbent = candidate
        parent = candidate.kernel
        step_dir = io_dir / f"inner_{step:03d}"
        step_dir.mkdir(exist_ok=True)
        parent_ms = parent.metrics["test_latency_ms"]["avg"]
        event = {"step": step, "parent": str(parent.code_path), "parent_ms": parent_ms}
        if not candidate.ncu_block:
            _, candidate.ncu_block = _profile_kernel(
                parent, step_dir / "profile_target.py", bench_script, task_path,
                args.device, args.model, proc_id, args, eval_dir / "profiles")
        evidence = "\n".join([parent.code, candidate.ncu_block[:1800], json.dumps(history[-3:])])
        specs = parent.metrics.get("input_specs")
        event["input_specs"] = specs
        observed = parent.metrics.get("warmed_forward", "unavailable")
        context = (f"Warmed forward replay (candidate function:return line): {json.dumps(observed)}\n"
                   f"Same-task Torch latency (ms): {baseline_ms}\n"
                   f"Measured input shapes and dtypes: {json.dumps(specs) if specs is not None else 'unavailable'}\n"
                   f"Target GPU: {args.gpu}\nCurrent latency (ms): {parent_ms}\n"
                   f"Code, profiling observations and earlier attempts:\n{evidence}")
        available = {k: b for k, b in branches.items() if not b.archived}
        can_restructure = bool(branches) and policy in ("restructure", "full") and getattr(args, "restructure", True) and not restructure_used
        dimension = None
        if branches:
            if not getattr(args, "joint_tuning", True):
                dimension = {"grid_and_parallel": "P", "block_tiling": "T", "memory_and_tuning": "M"}[stage["name"]]
            if policy in ("fixed", "restructure"):
                available = {active: branches[active]}
            cards = {k: {"structure": b.current.structure, "latency": b.current.kernel.metrics["test_latency_ms"]["avg"],
                         "profile": b.current.ncu_block[:700], "history": b.history[-2:] if k != active else "see earlier attempts",
                         "source": b.current.kernel.code[:2400] if k != active else "see current source"}
                     for k, b in available.items()}
            context += ("\nChange that produced the retained candidate: " + json.dumps(getattr(candidate, "measured_change", {}) or "initial seed")
                        + "\nMeasured case for current branch: " + _measured_case(parent.metrics)
                        + "\nCheck that the proposed change takes effect at this shape and initialization. "
                          "Resolve conditions and effective tile sizes using the measured case and source. "
                          "If revisiting a tested setting, identify the untested difference.")
            stage_name = stage["name"] if dimension else f"adaptive_{step}"
            context += schedule(stage_name, active, json.dumps(cards), can_restructure, history,
                                allow_joint=dimension is None, allow_stop=allow_stop)
            if not dimension:
                context += (f"\nRound {step} of {steps}. Reconsider P, T and M in any order. "
                            "Repeat a dimension for a new hypothesis or combine interacting dimensions.")
            if can_restructure:
                context += ("\nCompare the best tuning opportunity with a structural change now. "
                            "Only one restructure is available. If repeated launches, intermediate traffic "
                            "or serialized work dominate end-to-end and tuning cannot remove them, "
                            "prefer a viable new decomposition now. Account for its added costs.")
            event.update(stage=stage_name, previous_branch=active, restricted_dimension=dimension)
        base_prompt = diagnosis(context, branch_hco=bool(branches), dimension=dimension, allow_stop=allow_stop)
        prompt = base_prompt
        plan = None
        for retry in range(2):
            (step_dir / f"diagnosis_{retry}.txt").write_text(prompt)
            reply = call_llm(prompt, sys_prompt="You are the kernel profiling agent.",
                             log_path=log_path, call_type="inner_diagnosis", round_idx=step)
            (step_dir / f"diagnosis_reply_{retry}.txt").write_text(reply)
            try:
                plan = parse_plan(reply, branches=available if branches else None,
                                  allow_restructure=can_restructure, dimension=dimension, allow_stop=allow_stop)
                if plan["action"] == "restructure" and any(
                    b.current.structure.casefold() == plan["structure"].casefold() for b in branches.values()
                ):
                    raise ValueError("This form already exists; select its branch instead")
                break
            except ValueError as exc:
                plan = None
                event.setdefault("diagnosis_errors", []).append(str(exc)[:180])
                prompt = base_prompt + f"\nCorrect this schema error: {exc}"
        if plan is None and branches:
            record(dict(event, plan=None, outcome="invalid_advice"))
            continue
        if plan is None or plan["action"] == "stop":
            stats["stop_reason"] = "invalid_advice" if plan is None else "agent_stop"
            record(dict(event, plan=plan, outcome=stats["stop_reason"]))
            break
        stats["valid_plans"] += 1
        event["plan"] = plan
        if branches:
            active = plan["branch"]
            branch = branches[active]
            candidate, fastest, history = branch.current, branch.fastest, branch.history
            parent = candidate.kernel
            parent_ms = parent.metrics["test_latency_ms"]["avg"]
            event.update(branch=active, parent=str(parent.code_path), parent_ms=parent_ms)
            if plan["action"] == "restructure":
                restructure_used = True
        scope = scope_instruction(plan)
        if dimension and plan["action"] == "local":
            scope += f" Tune only dimension {dimension}; preserve the other hardware choices except mechanically required adjustments."
        if branches:
            if getattr(candidate, "measured_change", None):
                scope += " Retained parent change: " + json.dumps(candidate.measured_change)
            # Prefer overlap with the advised knobs, then the same dimension and recency.
            failures = [h for h in history if h.get("direction") and
                        h["outcome"] not in ("accepted", "verified_new_form")]
            knobs = set(re.findall(r"[a-z_]+", plan["direction"].lower()))
            common = {"the", "test", "for", "versus", "with", "and", "at", "on", "in", "a"}
            def relevance(h):
                words = set(re.findall(r"[a-z_]+", h["direction"].lower()))
                return (len((words & knobs) - common),
                        len(set(plan["dimensions"]) & set(h["dimensions"])), h["step"])
            if failures:
                failed = max(failures, key=relevance)
                scope += (" Related prior attempt on this branch: " + json.dumps(failed) +
                          ". Direction is the plan; edits are sampled. Timing applies to the complete candidate.")
                if failed["outcome"] == "insufficient_gain" and failed["correctness"] == "passed":
                    scope += (" Check the previous tradeoff at this shape. If revisiting that change, "
                              "offset its likely cost or test a distinct cause within the advised scope.")
            scope += (f" Measured case: {_measured_case(parent.metrics)}. "
                      "Check that the edited branch or parameter changes execution for this case; "
                      "if the suggested condition is inactive, choose a relevant change within the same scope.")
            if plan["action"] != "restructure":
                if dimension:
                    scope += f" Stage focus: {stage['description']}"
                scope += (" Start from the measured parent. "
                          "Preserve its executed kernel boundaries, intermediate tensors and layout conversions. "
                          "Tune the advised hardware choices on that path.")
        prompt = build_optimization_prompt(parent.code_path, args.gpu,
                                           ncu_metrics=candidate.ncu_block, model=args.model) + "\n" + scope
        for attempt in range(2):
            if branches and spent >= args.tuning_seconds:
                event["outcome"] = stats["stop_reason"] = "tuning_budget"
                break
            (step_dir / f"generation_{attempt}.txt").write_text(prompt)
            try:
                kernel = _llm_to_kernel(prompt, code_dir / f"inner_{step}_{attempt}", call_llm, step_dir,
                                        step * 10 + attempt, log_path=log_path,
                                        call_type="inner_repair" if attempt else "inner_generate")
            except (ValueError, RuntimeError) as exc:
                event.update(outcome="generation_failed", correctness="unverified", error=str(exc)[-1000:])
                break
            stats["generated_candidates"] += 1
            event.pop("error", None)
            event["candidate"] = str(kernel.code_path)
            diff_lines = list(difflib.unified_diff(parent.code.splitlines(), kernel.code.splitlines(),
                                                   fromfile="parent", tofile="proposal", lineterm=""))
            event["edit_excerpt"] = _edit_excerpt(diff_lines)
            (step_dir / "changes.diff").write_text("\n".join(diff_lines))
            started = time.monotonic()
            _bench_and_score(kernel, ref_py=task_path, device_idx=args.device, warmup=args.warmup,
                             repeat=args.repeat, tol=args.tol, rtol=args.rtol,
                             phase=f"inner_{step}_{attempt}", metrics_dir=eval_dir,
                             cached_baseline_ms=baseline_ms,
                             **({"timeout_s": args.tuning_seconds - spent} if branches else {}))
            if branches:
                spent += time.monotonic() - started
                event["tuning_seconds_total"] = stats["tuning_seconds_used"] = round(spent, 3)
            if not kernel.metrics.get("runnable"):
                error = kernel.metrics.get("message", "")
                event.update(outcome="evaluation_failed", error=error[-1000:])
                event["correctness"] = ("failed" if kernel.metrics.get("error_type") == "AccuracyError"
                                        or "Outputs are not close (" in error else "unverified")
                if attempt == 0:
                    event["repair_trigger"] = (error.strip().splitlines() or ["evaluation failed"])[-1][:160]
                    prompt = build_error_prompt(old_code=kernel.code, error_log=_last_n_lines(error),
                                                problem=None, gpu_name=args.gpu, error_history="",
                                                arch_path=task_path) + "\n" + scope
                continue
            latency = kernel.metrics["test_latency_ms"]["avg"]
            event.update(candidate_ms=latency, outcome="insufficient_gain")
            if attempt:
                event["repair_attempted"] = True
            checked = kernel.metrics.get("max_abs_err", -1) >= 0
            event["correctness"] = "passed" if checked else "unverified"
            stats["verified_candidates"] += int(checked)
            proposal = BeamCandidate(kernel=kernel, runnable=True, score=kernel.score)
            proposal.structure = candidate.structure
            if branches:
                def collect_trace(entry, label):
                    if executions(entry.ncu_block) or getattr(entry, "audit_trace", ""):
                        return
                    try:
                        entry.audit_trace = profile_nsys(entry.kernel.code_path, task_path,
                                                        args.device, step_dir / ("audit_" + label),
                                                        latency_ms=entry.kernel.metrics["test_latency_ms"]["avg"])
                    except (OSError, RuntimeError, ValueError, subprocess.SubprocessError) as exc:
                        event.setdefault("audit_errors", []).append(str(exc)[:200])
                collect_trace(candidate, "before")
                collect_trace(proposal, "after")
                if args.profiler == "nsys":
                    proposal.ncu_block = proposal.audit_trace
                audit = compare_forms(candidate, proposal, call_llm, step_dir / "audit", log_path, step)
                event["structure_audit"] = audit
                if audit["relation"] == "unknown":
                    event["outcome"] = "structure_unverified"
                    break
                if audit["relation"] == "changed" and not can_restructure:
                    event["outcome"] = "structure_out_of_scope"
                    break
            if branches and audit["relation"] == "changed":
                if plan["action"] != "restructure" and latency > parent_ms * (1 + args.inner_min_gain):
                    event["outcome"] = "incidental_structure_regression"
                    break
                restructure_used = True
                proposal.structure = audit["form"]
                for key, other_branch in branches.items():
                    if key == active:
                        continue
                    other_candidate = other_branch.current
                    collect_trace(other_candidate, key)
                    comparison = compare_forms(other_candidate, proposal, call_llm,
                                               step_dir / ("compare_" + key), log_path, step)
                    event.setdefault("pool_audits", {})[key] = comparison
                    if comparison["relation"] != "changed":
                        event["outcome"] = ("existing_form" if comparison["relation"] == "same"
                                            else "structure_unverified")
                        if comparison["relation"] == "same" and latency < other_branch.fastest.kernel.metrics["test_latency_ms"]["avg"]:
                            other_branch.fastest = proposal
                            if latency <= other_candidate.kernel.metrics["test_latency_ms"]["avg"] * (1 - args.inner_min_gain):
                                other_branch.current = proposal
                        break
                if event["outcome"] in ("existing_form", "structure_unverified"):
                    break
                if len(available) >= 2:
                    other = next(k for k in available if k != active)
                    branches[other].archived = True
                    event["archived_branch"] = other
                child = f"B{len(branches)}"
                branches[child] = SearchBranch(proposal, proposal)
                if policy == "restructure" and latency <= parent_ms * (1 - args.inner_min_gain) and latency < parent_ms:
                    active = child
                event.update(outcome="verified_new_form", new_branch=child)
                break
            if 0 < latency < fastest.kernel.metrics["test_latency_ms"]["avg"]:
                fastest = proposal
            if not (0 < latency < parent_ms and latency <= parent_ms * (1 - args.inner_min_gain)):
                break
            candidate = proposal
            stats["best_updates"] += 1
            event["outcome"] = "accepted"
            break
        if branches:
            branch.current, branch.fastest = candidate, fastest
            # An inconclusive audit never promotes a parent or creates an algorithm branch.
            # Keep disabled/exhausted restructure budgets isolated from unknown changes.
            if (event["outcome"] == "structure_unverified" and can_restructure
                    and event["correctness"] == "passed" and 0 < event["candidate_ms"] < parent_ms):
                role = f"unclassified_{step}"
                review_only[role] = proposal
                event["final_only"] = role
                stats.setdefault("unclassified_finalists", {})[role] = str(proposal.kernel.code_path)
        record(event)
        if event.get("correctness") == "passed":
            summary = event["history_summary"]
            proposal.measured_change = {k: summary[k] for k in (
                "direction", "edit_excerpt", "latency_delta_pct", "isolated_tuning_effect"
            ) if k in summary}
        scores.append(candidate.score)
        err_flags.append(event["outcome"] in ("generation_failed", "evaluation_failed"))
    finalists = _branch_finalists(branches) if branches else None
    if branches:
        # Keep the incumbent entering the last stage available even after promotion.
        finalists = {"incumbent": incumbent, **{
            role: c for role, c in finalists.items() if c.kernel.code_path != incumbent.kernel.code_path
        }}
        finalists.update(review_only)
    return _select_inner_final(candidate, fastest, task_path, args, eval_dir, baseline_ms, stats, finalists)


# ---------------------- task helpers -------------------
def _natural_sort_key(path: Path) -> tuple:
    """Extract leading number from filename for natural sorting (e.g., 2_xxx < 10_xxx < 31_xxx)."""
    import re
    name = path.stem
    match = re.match(r'^(\d+)', name)
    return (int(match.group(1)), name) if match else (float('inf'), name)

def _collect_tasks(maybe_dir: Path) -> List[Path]:
    """If a directory, return all .py files (naturally sorted by leading number); if a file, return [file]."""
    if maybe_dir.is_file():
        return [maybe_dir]
    if maybe_dir.is_dir():
        return sorted([p for p in maybe_dir.rglob("*.py") if p.is_file()], key=_natural_sort_key)
    raise FileNotFoundError(f"{maybe_dir} not found")


def _pick_first_n(tasks: List[Path], n: int) -> List[Path]:
    n = max(1, min(max(n, 0), len(tasks)))
    return tasks[:n]


def _pick_range(tasks: List[Path], start_idx: int, end_idx: int) -> List[Path]:
    """Pick tasks by file number prefix (not list index).

    Args:
        tasks: List of task paths (should be sorted by _natural_sort_key)
        start_idx: Start file number prefix (inclusive)
        end_idx: End file number prefix (inclusive). If 0, no upper limit.

    Returns:
        Tasks whose leading number is in range [start_idx, end_idx]
    """
    result = []
    for task in tasks:
        match = re.match(r'^(\d+)', task.stem)
        if match:
            file_num = int(match.group(1))
            # Check if file number is within range
            if file_num >= start_idx:
                if end_idx <= 0 or file_num <= end_idx:
                    result.append(task)
    return result


def _pick_task_ids(tasks: List[Path], task_ids: List[int]) -> List[Path]:
    if len(set(task_ids)) != len(task_ids):
        raise ValueError("Duplicate task IDs in --task_ids")
    by_id = {}
    for task in tasks:
        number, _ = _natural_sort_key(task)
        by_id.setdefault(number, []).append(task)
    picked = []
    for number in task_ids:
        matches = by_id.get(number, [])
        if not matches:
            raise ValueError(f"Task ID {number} does not exist in the selected directory")
        if len(matches) > 1:
            raise ValueError(f"Task ID {number} is ambiguous; pass a single level directory")
        picked.append(matches[0])
    return picked


def _plot_scores(save_path: Path, scores: List[float], err_flags: List[bool], title: str):
    """Plot per-round score curve; mark error rounds with an 'x'."""
    xs = list(range(len(scores)))
    plt.figure()
    plt.plot(xs, scores, marker="o")
    for x, y, bad in zip(xs, scores, err_flags):
        if bad:
            plt.scatter([x], [y], marker="x")
    plt.xlabel("Round")
    plt.ylabel("Speedup (ref/test)")
    plt.title(title)
    plt.grid(True, linestyle="--", alpha=0.5)
    save_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(save_path, bbox_inches="tight")
    plt.close()


def _append_usage_totals(log_path: Path) -> Dict[str, int]:
    """Append a totals row to usage.csv and return the summed token counts."""
    totals = {"input_tokens": 0, "output_tokens": 0, "total_tokens": 0}
    if not log_path.exists():
        return totals

    with log_path.open("r", newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        fieldnames = reader.fieldnames or []
        rows = list(reader)

    if not fieldnames or not rows:
        return totals

    for row in rows:
        if row.get("call_type") == "sum" or row.get("timestamp") == "Total":
            continue
        for key in totals:
            try:
                totals[key] += int(row.get(key, 0) or 0)
            except (TypeError, ValueError):
                continue

    total_row = {fn: "" for fn in fieldnames}
    for key, value in totals.items():
        if key in total_row:
            total_row[key] = str(value)

    with log_path.open("a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writerow(total_row)

    return totals


# --------------------- Tee Logger for Console + File -----------------
class TeeLogger:
    """Write to both console and file simultaneously."""
    def __init__(self, file_path: Path, stream):
        self.file = open(file_path, "w", encoding="utf-8")
        self.stream = stream
        self.lock = Lock()
        self.encoding = getattr(stream, 'encoding', 'utf-8')

    def write(self, message):
        with self.lock:
            self.stream.write(message)
            self.file.write(message)
            self.file.flush()

    def flush(self):
        with self.lock:
            self.stream.flush()
            self.file.flush()

    def close(self):
        self.file.close()


# --------------------- single-task run -----------------
def _run_single_task(task_path: Path, args, batch_dir: Path) -> Dict[str, Any]:
    import sys

    task_root = (batch_dir / task_path.stem).resolve()
    task_root.mkdir(parents=True, exist_ok=True)
    with closing(TeeLogger(task_root / "console.log", sys.stdout)) as out, \
         closing(TeeLogger(task_root / "console_stderr.log", sys.stderr)) as err:
        with redirect_stdout(out), redirect_stderr(err):
            return _run_task_search(task_path, args, task_root)


def _run_task_search(task_path, args, task_root):
    import os

    proc_id = os.getpid()
    code_dir = task_root / "code"
    eval_dir = task_root / "evaluation"
    fig_dir = task_root / "figures"
    io_dir = eval_dir / "llm_io"
    for directory in (code_dir, eval_dir, fig_dir, io_dir):
        directory.mkdir(parents=True, exist_ok=True)
    log_path = task_root / "usage.csv"

    # === Create test kernel file path (ref uses task_path directly) ===
    root_dir = Path(__file__).resolve().parent
    test_kernel = root_dir / f"test_kernel_{proc_id}.py"

    call_llm = _make_llm_caller(args)

    current_kernel: Optional[KernelIndividual] = None
    best_kernel: Optional[KernelIndividual] = None
    best_score: float = float("-inf")

    scores: List[float] = []
    err_flags: List[bool] = []
    last_score_for_curve = 0.0  # default baseline for plotting on early failures

    # ====== Step 1: Generate Multiple Seed Programs ======
    hardware_summary = dict(policy="inner_hco" if args.inner_hco else "fixed",
                            profiler=args.profiler, valid_plans=0, generated_candidates=0,
                            verified_candidates=0, best_updates=0, stop_reason="no_valid_seed")
    if args.branch_hco:
        hardware_summary.update(policy="branch_hco", branch_policy=args.branch_policy, joint_tuning=args.joint_tuning,
                                restructure=args.restructure and args.branch_policy in ("full", "restructure"))
    elif not args.inner_hco:
        hardware_summary.update(joint_tuning=False, restructure=False)
    hardware_summary.update(search_options(args))
    seed_limit = args.num_seeds
    pytorch_baseline_ms = None
    max_repair_per_seed = 1 if args.matched_seed_budget else 4
    hardware_summary.update(seed_limit=seed_limit, matched_seed_budget=args.matched_seed_budget,
                            max_repairs_per_seed=max_repair_per_seed)

    print(f"[Seed] Generating seed kernel...")
    seed_prompt = build_seed_prompt(arch_path=task_path, gpu_name=args.gpu, model=args.model)
    sketch = select_template(task_path, args.model) if seed_limit == 2 else ""
    accuracy_context = ""
    if sketch in CONV_SKETCHES or sketch in MM_SKETCHES:
        accuracy_context = (
            f"\nExternal output check: atol={args.tol}, rtol={args.rtol}. "
            "Preserve the full computation and output dtype. Estimate rounding over the full reduction. "
            "Leave error checks to the evaluator."
        )
        seed_prompt += accuracy_context + " Include operand formats and dot passes per K tile in the algorithm comment."
    prompt_file = io_dir / "seed_prompt.txt"
    prompt_file.write_text(seed_prompt, encoding="utf-8")

    bench_script = root_dir / "bench_ref_inputs_template.py"

    def analyze_seed(seed_idx, seed_candidate, seed_record, inventory, *, decide_seed=False):
        test_kernel = code_dir / f"test_kernel_analysis_seed{seed_idx}.py"
        with open(test_kernel, "w") as f:
            f.write(seed_candidate.kernel.code)

        _, ncu_block = _profile_kernel(
            seed_candidate.kernel, test_kernel, str(bench_script),
            task_path, args.device, args.model, proc_id, args, eval_dir / "profiles"
        )

        # Get latency information from seed
        seed_latency_ms = None
        if hasattr(seed_candidate.kernel, 'metrics') and seed_candidate.kernel.metrics:
            test_latency = seed_candidate.kernel.metrics.get('test_latency_ms', {})
            if isinstance(test_latency, dict) and 'avg' in test_latency:
                seed_latency_ms = test_latency['avg']

        # Build analysis prompt using algorithm_analysis
        analysis_prompt = build_algorithm_analysis_prompt(
            arch_path=task_path,
            gpu_name=args.gpu,
            cuda_code=seed_candidate.kernel.code,
            model=args.model,
            ncu_metrics_block=ncu_block if ncu_block != "No NCU metrics available" else "",
            current_latency_ms=seed_latency_ms,
            baseline_latency_ms=pytorch_baseline_ms,
        )

        analysis_prompt += "\nWarmed forward replay (candidate function:return line): " + json.dumps(
            seed_candidate.kernel.metrics.get("warmed_forward", "unavailable"))
        if args.branch_hco:
            analysis_prompt += algorithm_forms(seed_record["id"], inventory)
            seed_candidate.ncu_block = ncu_block
        if sketch:
            analysis_prompt += (
                "\nCheck whether this optional sketch covers a missing approach. "
                "Use executed code and timings to avoid repeating a tested implementation.\n" + sketch
            )

        if sketch in CONV_SKETCHES or sketch in MM_SKETCHES:
            analysis_prompt += accuracy_context
            analysis_prompt += "\nMeasured input and initialization: " + _measured_case(seed_candidate.kernel.metrics)
        if sketch in MM_SKETCHES:
            analysis_prompt += (
                "\nCompare measured end-to-end packing, multiply, merge and store costs where available. "
                "Identify a missing decomposition or operand layout and check its accuracy over the full K."
            )
        if sketch in CONV_SKETCHES:
            analysis_prompt += (
                "\nIf all tested contractions use multiple products, prioritize a viable single-pass "
                "contraction before adding transforms. If already tried, use observed accuracy and timing "
                "to target repeated loads, packing or intermediate writes. Compare padded K and output-channel "
                "utilization. Give the Code Agent the operand format and packing plan in the JSON. "
                "Reserve format changes for algorithm search or an allowed restructure."
            )

        if decide_seed:
            if sketch not in CONV_SKETCHES and sketch not in MM_SKETCHES:
                analysis_prompt += "\nMeasured case: " + _measured_case(seed_candidate.kernel.metrics)
            analysis_prompt += SEED_DECISION

        # Save analysis prompt
        analysis_prompt_file = io_dir / f"algorithm_analysis_prompt_seed{seed_idx}.txt"
        analysis_prompt_file.write_text(analysis_prompt, encoding="utf-8")

        # Call LLM for algorithm analysis
        print(f"[Hybrid] Requesting LLM analysis for seed {seed_idx + 1}...")
        analysis_result = call_llm(
            analysis_prompt,
            sys_prompt="You are an expert GPU kernel optimization architect. Analyze the kernel's algorithmic structure and identify high-level optimization opportunities.",
            log_path=log_path,
            call_type=f"algorithm_analysis_seed{seed_idx}",
            round_idx=1000 + seed_idx,
        )

        # Save analysis result
        analysis_result_file = io_dir / f"algorithm_analysis_result_seed{seed_idx}.txt"
        analysis_result_file.write_text(analysis_result, encoding="utf-8")

        return analysis_result

    def generate_seed(seed_idx, alternative=""):
        generation_prompt = seed_prompt
        if args.branch_hco:
            generation_prompt += "\nInclude a short # Algorithm: comment describing the actual decomposition."
        if alternative:
            first = implementation_evidence(seed_candidates[0].kernel)
            generation_prompt += (
                f"\nFirst implementation: {json.dumps(first)}. "
                f"Profile Agent's distinct second seed: {alternative}. "
                "Preserve reference semantics and live inputs. Use the proposed dataflow when viable."
            )
        elif seed_limit == 2:
            guidance = (
                "Seed focus: implement your strongest direct path for this shape. Favor native layout "
                "and an efficient main kernel; fuse cheap consumers when this avoids a materialized output.",
                "Seed focus: look for a different way to execute the dominant work, such as changing "
                "operand representation, convolution decomposition, or where intermediate state lives. "
                "Choose it when the expected savings cover conversion, synchronization and launch costs; "
                "otherwise use your strongest viable path.",
            )
            generation_prompt += "\n" + guidance[seed_idx]
            if sketch in CONV_SKETCHES:
                generation_prompt += (
                    "\nFirst explore a direct one-product-per-K-tile path with FP32 accumulation. "
                    "Consider FP16 or rounded TF32 if accurate. Avoid defaulting to three products "
                    "without a concrete numerical reason. Preserve all taps and live inputs."
                    if seed_idx == 0 else
                    "\nExplore a different data layout or decomposition that reuses input tiles. "
                    "Minimize total packing, contraction and output traffic, including any fused consumer."
                )
            if seed_idx == 1 and sketch in (GEMM, REDUCTION):
                generation_prompt += (
                    "\nExplore a packed or tile-cast projection with a different multiply path from "
                    "native FP32 and TF32x3. Prioritize operand format and dot count over tile or "
                    "epilogue variations. If accuracy rules it out, choose another viable decomposition. "
                    "Name the operand format and dot passes per K tile in the algorithm comment."
                )
            if seed_idx == 1 and sketch:
                generation_prompt += (
                    "\nOptional sketch for this shape. Adapt only when profitable and accurate. "
                    "Preserve all reference operations and live parameter dependencies.\n" + sketch
                )
        print(f"[Seed {seed_idx + 1}/{seed_limit}] Generating...")
        seed_io = io_dir / f"seed_{seed_idx}"
        seed_io.mkdir(exist_ok=True)
        (seed_io / "prompt.txt").write_text(generation_prompt, encoding="utf-8")
        return _llm_to_kernel(
            generation_prompt, code_dir / f"seed_{seed_idx}", call_llm, seed_io,
            seed_idx, log_path=log_path, call_type=f"seed_{seed_idx}",
        )

    seed_candidates: List[BeamCandidate] = []
    first_analysis = None
    algorithm_history = []
    parallel = seed_limit == 2 and not hardware_summary["adaptive_seeds"]
    if parallel:
        with ThreadPoolExecutor(max_workers=2) as pool:
            initial_kernels = list(pool.map(generate_seed, range(2)))

    for seed_idx in range(seed_limit):
        alternative = ""
        if seed_idx == 1 and hardware_summary["adaptive_seeds"]:
            first = seed_candidates[0]
            if first.runnable:
                # Reuse this diagnosis for the first refinement, even if no second seed is needed.
                record = dict(id="seed_0", **implementation_evidence(first.kernel))
                first_analysis = analyze_seed(0, first, record, [record], decide_seed=True)
                decision = seed_decision(first_analysis)
            else:
                decision = dict(generate=True, structure="", reason="first_seed_failed_after_repairs")
            hardware_summary["second_seed_decision"] = decision
            print(f"[Seed] Second seed decision: {decision}")
            if not decision["generate"]:
                break
            alternative = decision["structure"]
        current_kernel = initial_kernels[seed_idx] if parallel else generate_seed(seed_idx, alternative)
        # Benchmark seed
        baseline_result = _bench_and_score(
            current_kernel,
            ref_py=task_path,
            device_idx=args.device,
            warmup=args.warmup,
            repeat=args.repeat,
            tol=args.tol,
            rtol=args.rtol,
            phase=f"seed_{seed_idx}",
            metrics_dir=eval_dir,
            cached_baseline_ms=pytorch_baseline_ms,
        )
        if pytorch_baseline_ms is None and baseline_result is not None:
            pytorch_baseline_ms = baseline_result

        runnable = bool(current_kernel.metrics.get("runnable"))
        this_score = current_kernel.score if (current_kernel.score is not None and runnable) else 0.0

        # ====== Step 1.5: Repair immediately if seed failed ======
        if not runnable or this_score == 0:
            print(f"[Seed {seed_idx + 1}] Failed, attempting repair...")

            repair_attempt = 0
            error_history_list = []

            while (not runnable or this_score == 0) and repair_attempt < max_repair_per_seed:
                repair_attempt += 1
                error_log = _last_n_lines(getattr(current_kernel, "metrics", {}).get("message", ""))

                repair_prompt = build_error_prompt(
                    old_code=current_kernel.code,
                    error_log=error_log,
                    problem=None,
                    gpu_name=args.gpu,
                    error_history="\n".join(error_history_list) if error_history_list else "",
                    arch_path=task_path,
                )
                repair_prompt += accuracy_context
                prompt_file = io_dir / f"seed_{seed_idx}_repair_{repair_attempt}_prompt.txt"
                prompt_file.write_text(repair_prompt, encoding="utf-8")

                current_kernel = _llm_to_kernel(
                    repair_prompt, code_dir, call_llm, io_dir,
                    seed_idx * 100 + repair_attempt,
                    log_path=log_path,
                    call_type=f"seed_{seed_idx}_repair_{repair_attempt}",
                )

                _bench_and_score(
                    current_kernel,
                    ref_py=task_path,
                    device_idx=args.device,
                    warmup=args.warmup,
                    repeat=args.repeat,
                    tol=args.tol,
                    rtol=args.rtol,
                    phase=f"seed_{seed_idx}_repair_{repair_attempt}",
                    metrics_dir=eval_dir,
                    cached_baseline_ms=pytorch_baseline_ms,
                )

                runnable = bool(current_kernel.metrics.get("runnable"))
                this_score = current_kernel.score if (current_kernel.score is not None and runnable) else 0.0

                if runnable and this_score > 0:
                    scores.append(this_score)
                    err_flags.append(False)
                    last_score_for_curve = this_score
                    if this_score > best_score:
                        best_score = this_score
                        best_kernel = current_kernel
                        with open(test_kernel, "w") as f:
                            f.write(best_kernel.code)
                    print(f"[Seed {seed_idx + 1} Repair] Score: {this_score:.4f} ✓")
                    break
                else:
                    scores.append(last_score_for_curve)
                    err_flags.append(True)
                    if error_log.strip():
                        error_lines = error_log.strip().splitlines()
                        key_lines = error_lines[-3:] if len(error_lines) > 3 else error_lines
                        error_summary = " | ".join(line.strip() for line in key_lines if line.strip())
                        error_history_list.append(f"[Attempt {repair_attempt}] {error_summary[:200]}")

        # Add to candidates
        if runnable and this_score > 0:
            seed_candidates.append(BeamCandidate(
                kernel=current_kernel,
                score=this_score,
                runnable=True,
            ))
            last_score_for_curve = this_score
            scores.append(this_score)
            err_flags.append(False)
            if this_score > best_score:
                best_score = this_score
                best_kernel = current_kernel
                with open(test_kernel, "w") as f:
                    f.write(best_kernel.code)
            print(f"[Seed {seed_idx + 1}] Final score: {this_score:.4f} ✓")

        else:
            # After all repair attempts, still failed
            seed_candidates.append(BeamCandidate(
                kernel=current_kernel,
                score=0.0,
                runnable=False,
            ))
            scores.append(0.0)
            err_flags.append(True)
            print(f"[Seed {seed_idx + 1}] Failed after {repair_attempt} repair attempts ✗")

    num_seeds_actual = len(seed_candidates)
    algorithm_slots = 4 - num_seeds_actual if args.matched_seed_budget else num_seeds_actual
    hardware_summary.update(num_seeds=num_seeds_actual, algorithm_slots=algorithm_slots)

    # Filter to only runnable seeds
    runnable_seeds = [c for c in seed_candidates if c.runnable]
    if not runnable_seeds:
        print(f"[ERROR] No runnable seeds after repair. Stopping.")
    else:
        # ====== Step 3: Hybrid Strategy - Algorithm Analysis for sub-1.0 seeds ======
        # All candidates pool: original seeds + algorithm-optimized seeds
        all_candidates = list(runnable_seeds)
        if args.branch_hco:
            algorithm_history = [dict(id=f"seed_{i}", **implementation_evidence(c.kernel))
                                 for i, c in enumerate(seed_candidates)]
            records_by_path = {c.kernel.code_path: record for c, record in zip(seed_candidates, algorithm_history)}
            hardware_summary["algorithm_history"] = algorithm_history

        # Always attempt algorithm analysis for all model types (level1/2/3)
        # This can potentially optimize further (e.g., 1.2x -> 1.8x)
        print(f"\n{'='*80}")
        print(f"[Hybrid Strategy] Analyzing all seeds for algorithmic optimization...")
        seeds_below_1 = [s for s in runnable_seeds if s.score < 1.0]
        seeds_above_1 = [s for s in runnable_seeds if s.score >= 1.0]
        if seeds_below_1:
            print(f"[Hybrid Strategy] - {len(seeds_below_1)} seed(s) with score < 1.0 (rescue)")
        if seeds_above_1:
            print(f"[Hybrid Strategy] - {len(seeds_above_1)} seed(s) with score >= 1.0 (further optimization)")
        print(f"{'='*80}")

        # Analyze each seed regardless of score
        # Reinvest the missing seed and its refinement in the best verified descendant.
        extra_slots = algorithm_slots - num_seeds_actual
        for seed_idx in range(num_seeds_actual + extra_slots):
            seed_candidate = (seed_candidates[seed_idx] if seed_idx < num_seeds_actual
                              else max(all_candidates, key=lambda c: c.score))
            if not seed_candidate.runnable:
                continue
            if seed_candidate.score >= 1.0:
                print(f"\n[Hybrid] Seed {seed_idx + 1}: score={seed_candidate.score:.4f} >= 1.0")
                print(f"[Hybrid] Attempting algorithm analysis for further optimization...")
            else:
                print(f"\n[Hybrid] Seed {seed_idx + 1}: score={seed_candidate.score:.4f} < 1.0")
                print(f"[Hybrid] Attempting algorithm analysis rescue...")

            seed_record = records_by_path[seed_candidate.kernel.code_path] if args.branch_hco else None
            if seed_idx == 0 and first_analysis is not None:
                analysis_result = first_analysis
            else:
                analysis_result = analyze_seed(seed_idx, seed_candidate, seed_record, algorithm_history)

            # Extract analysis and check if worth optimizing
            try:
                # Parse JSON analysis result
                analysis_json = extract_json(analysis_result)
                if analysis_json:
                    if args.branch_hco:
                        seed_candidate.structure = str(analysis_json.get("structure") or "")[:140]
                        seed_record["structure"] = seed_candidate.structure
                    worth_optimizing = analysis_json.get('worth_optimizing', 'yes').lower()
                    reason = analysis_json.get('reason', 'N/A')

                    print(f"[Hybrid] Worth optimizing: {worth_optimizing}")
                    print(f"[Hybrid] Reason: {reason}")

                    # Check if optimization is worthwhile
                    if worth_optimizing == 'no':
                        print(f"[Hybrid] ⊘ Skipping optimization for seed {seed_idx + 1} (not worth optimizing)")
                        continue

                    if args.branch_hco:
                        attempt_record = {
                            "id": f"refinement_{seed_idx}", "parent": seed_record["id"], "proposed_form": str(analysis_json.get("alternative") or "")[:140],
                            "change": str(analysis_json.get("modification plan") or "")[:280],
                            "status": "generation_failed",
                        }
                        algorithm_history.append(attempt_record)

                    # Continue with optimization if worthwhile
                    print(f"[Hybrid] Analysis complete for seed {seed_idx + 1}, generating optimized kernel...")
                    print(f"[Hybrid] Bottleneck: {analysis_json.get('bottleneck', 'N/A')[:80]}...")
                    print(f"[Hybrid] Optimization: {analysis_json.get('optimisation method', 'N/A')[:80]}...")
                    print(f"[Hybrid] Expected speedup: {analysis_json.get('expected_speedup', 'N/A')}")

                    # Read PyTorch reference code
                    pytorch_code = task_path.read_text(encoding="utf-8")

                    # Build prompt for generating optimized seed based on analysis
                    optimization_instruction = build_optimization_from_analysis_prompt(
                        gpu_name=args.gpu,
                        bottleneck=analysis_json.get('bottleneck', 'N/A'),
                        optimization_method=analysis_json.get('optimisation method', 'N/A'),
                        modification_plan=analysis_json.get('modification plan', 'N/A'),
                        expected_speedup=analysis_json.get('expected_speedup', 'N/A'),
                        current_kernel=seed_candidate.kernel.code,
                        pytorch_reference=pytorch_code,
                    )

                    optimization_instruction += accuracy_context
                    # Save optimization prompt
                    optimization_prompt_file = io_dir / f"optimization_from_analysis_prompt_seed{seed_idx}.txt"
                    optimization_prompt_file.write_text(optimization_instruction, encoding="utf-8")

                    # Generate optimized seed
                    optimized_kernel = _llm_to_kernel(
                        optimization_instruction, code_dir, call_llm, io_dir,
                        2000 + seed_idx, log_path=log_path, call_type=f"algorithm_optimized_seed{seed_idx}",
                    )

                    # Benchmark optimized seed
                    baseline_result = _bench_and_score(
                        optimized_kernel,
                        ref_py=task_path,
                        device_idx=args.device,
                        warmup=args.warmup,
                        repeat=args.repeat,
                        tol=args.tol,
                        rtol=args.rtol,
                        phase=f"algorithm_optimized_seed{seed_idx}",
                        metrics_dir=eval_dir,
                        cached_baseline_ms=pytorch_baseline_ms,
                    )

                    runnable = bool(optimized_kernel.metrics.get("runnable"))
                    optimized_score = optimized_kernel.score if (optimized_kernel.score is not None and runnable) else 0.0

                    # Repair if algorithm-optimized kernel failed
                    max_algo_repair = 1
                    algo_repair_attempt = 0
                    while (not runnable or optimized_score == 0) and algo_repair_attempt < max_algo_repair:
                        algo_repair_attempt += 1
                        print(f"[Hybrid] Algorithm-optimized kernel failed, attempting repair...")

                        error_log = _last_n_lines(getattr(optimized_kernel, "metrics", {}).get("message", ""))
                        repair_prompt = build_error_prompt(
                            old_code=optimized_kernel.code,
                            error_log=error_log,
                            problem=None,
                            gpu_name=args.gpu,
                            error_history="",
                            arch_path=task_path,
                        )

                        repair_prompt += accuracy_context
                        optimized_kernel = _llm_to_kernel(
                            repair_prompt, code_dir, call_llm, io_dir,
                            3000 + seed_idx * 10 + algo_repair_attempt,
                            log_path=log_path,
                            call_type=f"algorithm_optimized_seed{seed_idx}_repair{algo_repair_attempt}",
                        )

                        _bench_and_score(
                            optimized_kernel,
                            ref_py=task_path,
                            device_idx=args.device,
                            warmup=args.warmup,
                            repeat=args.repeat,
                            tol=args.tol,
                            rtol=args.rtol,
                            phase=f"algorithm_optimized_seed{seed_idx}_repair{algo_repair_attempt}",
                            metrics_dir=eval_dir,
                            cached_baseline_ms=pytorch_baseline_ms,
                        )

                        runnable = bool(optimized_kernel.metrics.get("runnable"))
                        optimized_score = optimized_kernel.score if (optimized_kernel.score is not None and runnable) else 0.0

                        if runnable and optimized_score > 0:
                            print(f"[Hybrid] ✓ Repair successful for algorithm-optimized seed {seed_idx + 1}")
                            break

                    if args.branch_hco:
                        attempt_record.update(implementation_evidence(optimized_kernel))
                        records_by_path[optimized_kernel.code_path] = attempt_record
                    if runnable and optimized_score > 0:
                        print(f"[Hybrid] ✓ Rescue successful: {seed_candidate.score:.4f} → {optimized_score:.4f}")
                        # Add to all candidates pool
                        all_candidates.append(BeamCandidate(
                            kernel=optimized_kernel,
                            structure=str(analysis_json.get("alternative") or "")[:140],
                            score=optimized_score,
                            runnable=True,
                        ))
                        if optimized_score > best_score:
                            best_score = optimized_score
                            best_kernel = optimized_kernel
                    else:
                        print(f"[Hybrid] ✗ Rescue failed, keeping original seed")

            except Exception as e:
                print(f"[Hybrid] ✗ Algorithm analysis failed for seed {seed_idx + 1}: {e}")
                print(f"[Hybrid] Continuing with original seed...")

        # ====== Step 4: Select Best Candidate from All (seeds + algo-optimized) ======
        print(f"\n{'='*80}")
        print(f"[Hybrid] Candidate Selection")
        print(f"{'='*80}")
        print(f"[Hybrid] Total candidates: {len(all_candidates)}")
        for idx, cand in enumerate(all_candidates):
            if idx < len(runnable_seeds):
                kernel_type = f"seed {idx + 1}"
            else:
                # Algorithm-optimized kernels
                kernel_type = "algorithm-refined candidate"
            print(f"  [{idx + 1}] {kernel_type}: {cand.score:.4f}")

        # Select best candidate
        best_candidate = max(all_candidates, key=lambda c: c.score)
        print(f"\n[Hybrid] ★ Selected best candidate: score={best_candidate.score:.4f}")

        # Update best_score and best_kernel
        if best_candidate.score > best_score:
            best_score = best_candidate.score
            best_kernel = best_candidate.kernel

        # ====== Step 5: Three-stage Optimization (with conditional persistent kernel check) ======
        # Check if the best candidate is a persistent kernel
        is_persistent = is_persistent_kernel(best_candidate.kernel.code)
        skip_3stage = False

        if is_persistent and not args.inner_hco:
            print(f"\n{'='*80}")
            print(f"[3-Stage] Persistent kernel detected!")

            # Conditional skip: only skip if performance is already good
            if best_candidate.score >= 1.0:
                print(f"[3-Stage] Score={best_candidate.score:.4f} >= 1.0")
                print(f"[3-Stage] Skipping 3-stage optimization to preserve performance.")
                skip_3stage = True
            else:
                print(f"[3-Stage] Score={best_candidate.score:.4f} < 1.0")
                print(f"[3-Stage] Running 3-stage optimization (may have Grid config issues).")
                skip_3stage = False

            print(f"{'='*80}")

        if args.inner_hco:
            final = _refine_inner(best_candidate, task_path, args, call_llm, code_dir, eval_dir,
                                  io_dir, log_path, pytorch_baseline_ms, str(bench_script),
                                  proc_id, scores, err_flags, hardware_summary,
                                  pool=all_candidates if args.branch_hco else None)
            best_kernel, best_score = final.kernel, final.score
            (code_dir / "best_kernel.py").write_text(best_kernel.code, encoding="utf-8")
        elif skip_3stage:
            hardware_summary["stop_reason"] = "persistent_kernel_skip"
            # Use the best candidate as final result
            stage_round = 0
            score_history = [best_score]
            candidates: List[BeamCandidate] = [best_candidate]

        else:
            if is_persistent and best_candidate.score < 1.0:
                print(f"\n[Optimization] Starting 3-stage optimization for persistent kernel with score < 1.0...")
            else:
                print(f"\n[Optimization] Starting 3-stage optimization...")

            stage_round = 0
            score_history = [best_score]

            # Initialize with best candidate only (greedy)
            candidates: List[BeamCandidate] = [best_candidate]

            # Setup bench script once
            bench_script = root_dir / "bench_ref_inputs_template.py"

            hardware_summary["stop_reason"] = "fixed_stages_complete"
            for stage_idx in range(len(OPTIMIZATION_STAGES)):
                stage = OPTIMIZATION_STAGES[stage_idx]
                stage_name = stage["name"]
                stage_description = stage["description"]

                print(f"\n{'='*80}")
                print(f"[Stage {stage_idx + 1}/{len(OPTIMIZATION_STAGES)}] {stage_name}")
                print(f"Description: {stage_description}")
                print(f"Current candidates: {len(candidates)}, best score: {best_score:.4f}")
                print(f"{'='*80}")

                # Filter to only runnable candidates
                candidates = [c for c in candidates if c.runnable]
                if not candidates:
                    print(f"[ERROR] No runnable candidates at stage {stage_idx + 1}. Stopping.")
                    break

                # Final stage: use single best candidate (greedy)
                if stage_idx == len(OPTIMIZATION_STAGES) - 1 and len(candidates) > 1:
                    candidates = [max(candidates)]
                    print(f"[Stage {stage_idx + 1}] Final stage: using best candidate (score={candidates[0].score:.4f})")

                # Profile the best candidate to get NCU metrics
                base_candidate = candidates[0]
                if not base_candidate.ncu_block:
                    print(f"[Stage {stage_idx + 1}] Profiling best candidate...")
                    metrics_df, metrics_block = _profile_kernel(
                        base_candidate.kernel, test_kernel, str(bench_script),
                        task_path, args.device, args.model, proc_id, args, eval_dir / "profiles"
                    )
                    base_candidate.metrics_df = metrics_df
                    base_candidate.ncu_block = metrics_block

                # Optimize the best candidate
                stage_round += 1
                print(f"[Stage {stage_idx + 1}] Generating optimized kernel...")

                hardware_summary["valid_plans"] += 1
                # Generate optimized kernel
                new_kernel = _optimize_stage_single(
                    base_kernel=base_candidate.kernel,
                    stage_idx=stage_idx,
                    stage_name=stage_name,
                    stage_description=stage_description,
                    ncu_block=base_candidate.ncu_block,
                    args=args,
                    call_llm=call_llm,
                    code_dir=code_dir,
                    io_dir=io_dir,
                    log_path=log_path,
                    stage_round=stage_round,
                    beam_idx=0,
                )

                # Benchmark the new kernel
                _bench_and_score(
                    new_kernel,
                    ref_py=task_path,
                    device_idx=args.device,
                    warmup=args.warmup,
                    repeat=args.repeat,
                    tol=args.tol,
                    rtol=args.rtol,
                    phase=f"stage{stage_idx + 1}_{stage_name}",
                    metrics_dir=eval_dir,
                    cached_baseline_ms=pytorch_baseline_ms,
                )

                hardware_summary["generated_candidates"] += 1
                hardware_summary["verified_candidates"] += int(isfinite(new_kernel.score) and new_kernel.metrics.get("max_abs_err", -1) >= 0)
                # Check if optimization succeeded
                is_runnable = bool(getattr(new_kernel, "metrics", {}).get("runnable", False))
                new_score = new_kernel.score if (new_kernel.score is not None and is_runnable) else float("-inf")

                # If optimization failed, try repair (max 1 attempt)
                if not is_runnable:
                    print(f"  Optimization failed, attempting repair...")
                    error_log = _last_n_lines(getattr(new_kernel, "metrics", {}).get("message", ""))

                    # Generate repair directly
                    repair_prompt = build_error_prompt(
                        old_code=new_kernel.code,
                        error_log=error_log,
                        problem=None,
                        gpu_name=args.gpu,
                        error_history="",
                        arch_path=task_path,
                    )
                    prompt_file = io_dir / f"stage{stage_idx + 1}_repair_prompt.txt"
                    prompt_file.write_text(repair_prompt, encoding="utf-8")

                    new_kernel = _llm_to_kernel(
                        repair_prompt, code_dir, call_llm, io_dir,
                        stage_round + 100,
                        log_path=log_path,
                        call_type=f"stage{stage_idx + 1}_repair",
                    )

                    # Re-benchmark repaired kernel
                    _bench_and_score(
                        new_kernel,
                        ref_py=task_path,
                        device_idx=args.device,
                        warmup=args.warmup,
                        repeat=args.repeat,
                        tol=args.tol,
                        rtol=args.rtol,
                        phase=f"stage{stage_idx + 1}_{stage_name}_repair",
                        metrics_dir=eval_dir,
                        cached_baseline_ms=pytorch_baseline_ms,
                    )

                    hardware_summary["generated_candidates"] += 1
                    hardware_summary["verified_candidates"] += int(isfinite(new_kernel.score) and new_kernel.metrics.get("max_abs_err", -1) >= 0)
                    is_runnable = bool(getattr(new_kernel, "metrics", {}).get("runnable", False))
                    new_score = new_kernel.score if (new_kernel.score is not None and is_runnable) else float("-inf")

                # Update candidates based on optimization result
                if is_runnable:
                    # Use new optimized kernel
                    candidates = [BeamCandidate(
                        kernel=new_kernel,
                        score=new_score,
                        runnable=True,
                        ncu_block="",  # Will be profiled in next stage if needed
                    )]
                    last_score_for_curve = new_score
                    scores.append(new_score)
                    err_flags.append(False)
                    print(f"  Optimized kernel score: {new_score:.4f} ✓")
                else:
                    # Keep previous candidate if optimization failed
                    scores.append(last_score_for_curve)
                    err_flags.append(True)
                    print(f"  Optimization failed, keeping previous candidate ✗")

                # Update global best
                if candidates[0].score > best_score:
                    hardware_summary["best_updates"] += 1
                    best_score = candidates[0].score
                    best_kernel = candidates[0].kernel
                    with open(test_kernel, "w") as f:
                        f.write(best_kernel.code)
                    print(f"[Stage {stage_idx + 1}] ★ New best score: {best_score:.4f}")
                else:
                    print(f"[Stage {stage_idx + 1}] Current: {candidates[0].score:.4f} (global best: {best_score:.4f})")

                score_history.append(best_score)

    # plot per-task curve
    fig_path = fig_dir / f"{task_path.stem}_score.png"
    _plot_scores(fig_path, scores, err_flags, title=f"{task_path.stem} (best={best_score:.4f})")
    print(f"[{task_path.name}] Figure saved to: {fig_path}")

    usage_totals = _append_usage_totals(log_path)

    return {
        "hardware_search": hardware_summary,
        "task": str(task_path),
        "best_score": float(best_score) if best_score != float("-inf") else 0.0,
        "best_runnable": bool(getattr(best_kernel, "metrics", {}).get("runnable", False)) if best_kernel else False,
        "task_dir": str(task_root),
        "figure": str(fig_path),
        "input_tokens_sum": usage_totals["input_tokens"],
        "output_tokens_sum": usage_totals["output_tokens"],
        "total_tokens_sum": usage_totals["total_tokens"],
    }


# --------------------- summary saving ------------------
def _save_global_summary(batch_dir: Path, summary: List[Dict[str, Any]], avg_speedup: float, accuracy: float, total_tokens_sum: float) -> None:
    """Save summary.json and summary.csv under the batch_dir."""
    batch_dir.mkdir(parents=True, exist_ok=True)

    # Calculate additional statistics for failed tasks
    total_tasks = len(summary)
    successful_tasks = sum(1 for s in summary if s["best_runnable"])
    failed_tasks = total_tasks - successful_tasks

    # JSON - Enhanced with failure statistics
    out_json = {
        "avg_speedup": avg_speedup,
        "accuracy": accuracy,
        "total_tokens_sum": total_tokens_sum,
        "num_tasks": total_tasks,
        "successful_tasks": successful_tasks,
        "failed_tasks": failed_tasks,
        "tasks": summary,
        "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
    }
    (batch_dir / "summary.json").write_text(json.dumps(out_json, indent=2), encoding="utf-8")

    # CSV - Handle missing 'figure' field for failed tasks
    csv_path = batch_dir / "summary.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["task", "best_score", "best_runnable", "task_dir", "figure", "status", "error"])
        for s in summary:
            writer.writerow([
                s["task"],
                f'{s["best_score"]:.6f}',
                int(bool(s["best_runnable"])),
                s["task_dir"],
                s.get("figure", "N/A"),
                s.get("status", "completed"),
                s.get("error", "")[:200]  # Truncate long error messages
            ])
        writer.writerow([])
        writer.writerow(["avg_speedup", f"{avg_speedup:.6f}"])
        writer.writerow(["accuracy", f"{accuracy:.6f}"])
        writer.writerow(["successful_tasks", str(successful_tasks)])
        writer.writerow(["failed_tasks", str(failed_tasks)])
        writer.writerow(["total_tokens_sum", f"{int(total_tokens_sum)}"])

    print(f"[GLOBAL] Saved: {batch_dir/'summary.json'}")
    print(f"[GLOBAL] Saved: {csv_path}")


# --------------------------- main ----------------------
def main():
    args = _build_arg_parser().parse_args()
    if args.fusion and args.model == MODEL_SINGLE:
        args.model = MODEL_FUSION

    # All four ablation arms share one controller, including the EGG baseline.
    args.branch_hco = args.branch_hco or not args.inner_hco
    if args.num_seeds < 1:
        raise ValueError("--num_seeds must be positive")
    if args.matched_seed_budget and (not args.branch_hco or args.num_seeds not in (1, 2)):
        raise ValueError("--matched_seed_budget requires EGG 2.0 and one or two seeds")
    if args.branch_hco and args.num_seeds != 2 and not args.matched_seed_budget:
        raise ValueError("Use --matched_seed_budget for a single-seed EGG 2.0 ablation")
    if args.inner_hco and not args.branch_hco and (not args.joint_tuning or not args.restructure):
        raise ValueError("Hardware ablation options are incompatible with single-branch --inner_hco")
    if args.branch_policy != "restructure" and not args.branch_hco:
        raise ValueError("Branch routing options require EGG 2.0")
    if args.branch_hco:
        args.inner_hco = True
        if not isfinite(args.tuning_seconds) or args.tuning_seconds <= 0:
            raise ValueError("--tuning_seconds must be positive and finite")
    if args.inner_hco and (args.num_steps < 0 or not 0 <= args.inner_min_gain < 1):
        raise ValueError("Inner HCO requires nonnegative steps and a minimum gain in [0, 1)")

    if args.task_ids and args.arch_py.is_file():
        raise ValueError("--task_ids requires a level directory as input")
    all_tasks = _collect_tasks(args.arch_py)

    # ---- Create ONE batch folder for this run ----
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    run_tag = _build_run_tag(args.server_type, args.model_name)
    # batch name hints: single file uses file stem; directory uses 'batch'
    if args.arch_py.is_file():
        batch_name = f"{stamp}_{args.arch_py.stem}_{run_tag}"
    else:
        if args.task_ids:
            if args.first_n or args.start_idx or args.end_idx:
                raise ValueError("--task_ids cannot be combined with a count or range")
            picked = _pick_task_ids(all_tasks, args.task_ids)
            pick_note = f"ids{args.task_ids[0]}_count{len(picked)}"
        elif args.start_idx > 0 or args.end_idx > 0:
            picked = _pick_range(all_tasks, args.start_idx, args.end_idx)
            end_note = args.end_idx if args.end_idx > 0 else "end"
            pick_note = f"range{args.start_idx}to{end_note}"
        else:
            picked = _pick_first_n(all_tasks, args.first_n or 1)
            pick_note = f"first{len(picked)}"
        batch_name = f"{stamp}_batch_{pick_note}_{run_tag}"
    batch_dir = (args.work_dir / batch_name).resolve()
    batch_dir.mkdir(parents=True, exist_ok=True)
    print(f"[BATCH] Output folder: {batch_dir}")

    # single file → run once (still inside the same batch folder)
    if args.arch_py.is_file():
        try:
            res = _run_single_task(all_tasks[0], args, batch_dir=batch_dir)
            print(f"[SUCCESS] Task completed successfully")
        except Exception as e:
            error_msg = str(e)
            print(f"\033[91m[ERROR] Task failed: {all_tasks[0].name}\033[0m")
            print(f"\033[91mError details: {error_msg}\033[0m")
            # Create a failed result entry
            res = {
                "task": str(all_tasks[0]),
                "best_score": 0.0,
                "best_runnable": False,
                "task_dir": str((batch_dir / all_tasks[0].stem).resolve()),
                "error": error_msg,
                "status": "failed"
            }

        summary = [res]
        avg_speedup = res["best_score"]
        accuracy = 1.0 if res["best_runnable"] else 0.0
        total_tokens_sum = res.get("total_tokens_sum", 0)
        print(f"[SUMMARY] {res}")
        print(f"[GLOBAL] Avg speedup={avg_speedup:.4f}, Accuracy={accuracy:.4f}")

        _save_global_summary(batch_dir, summary, avg_speedup, accuracy, total_tokens_sum)
        return

    print(f"[Task Picker] Selected {len(picked)} tasks: " + ", ".join(p.name for p in picked))

    summary: List[Dict[str, Any]] = []
    for i, task in enumerate(picked, 1):
        print(f"\n===== [{i}/{len(picked)}] Running task: {task} =====")
        try:
            res = _run_single_task(task, args, batch_dir=batch_dir)
            summary.append(res)
            print(f"[SUCCESS] Task {i}/{len(picked)} completed: {task.name}")
        except Exception as e:
            error_msg = str(e)
            print(f"\033[91m[ERROR] Task {i}/{len(picked)} failed: {task.name}\033[0m")
            print(f"\033[91mError details: {error_msg}\033[0m")
            # Record failed task in summary
            failed_res = {
                "task": str(task),
                "best_score": 0.0,
                "best_runnable": False,
                "task_dir": str((batch_dir / task.stem).resolve()),
                "error": error_msg,
                "status": "failed"
            }
            summary.append(failed_res)
            print(f"[CONTINUE] Moving to next task...")

    # global summary using each task's best kernel
    if summary:
        # Calculate statistics
        total_tasks = len(summary)
        successful_tasks = sum(1 for s in summary if s["best_runnable"])
        failed_tasks = total_tasks - successful_tasks
        avg_speedup = sum(s["best_score"] for s in summary) / len(summary)
        accuracy = successful_tasks / total_tasks
        total_tokens_sum = sum(int(s.get("total_tokens_sum", 0) or 0) for s in summary)

        # Print detailed summary
        print("\n===== SUMMARY =====")
        print(f"Total tasks: {total_tasks}")
        print(f"Successful tasks: {successful_tasks}")
        print(f"Failed tasks: {failed_tasks}")
        print("\n[Task Details]")
        for s in summary:
            status_mark = "✓" if s["best_runnable"] else "✗"
            print(f"{status_mark} {s['task']}: best_score={s['best_score']:.4f}  runnable={s['best_runnable']}  fig={s.get('figure', 'N/A')}")

        # List failed tasks with error details
        if failed_tasks > 0:
            print("\n[FAILED TASKS DETAILS]")
            for s in summary:
                if not s["best_runnable"]:
                    task_name = Path(s["task"]).name
                    error_info = s.get("error", "Unknown error")
                    print(f"  - {task_name}: {error_info[:150]}...")

        print(f"\n[GLOBAL] Avg speedup={avg_speedup:.4f}, Accuracy={accuracy:.4f} ({successful_tasks}/{total_tasks})")

        # ---- save under the SAME batch folder ----
        _save_global_summary(batch_dir, summary, avg_speedup, accuracy, total_tokens_sum)
    else:
        print("No tasks were run.")


if __name__ == "__main__":
	main()
