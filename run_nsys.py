"""Capture a warmed-up CUDA timeline separately from benchmark timing."""
import csv
from functools import lru_cache
import math
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile


CAPTURE_REPEATS = 10


def summarize(csv_path, *, repeats, latency_ms=None):
    """Normalize a kernel sum report against the separately timed candidate."""
    if repeats <= 0:
        raise ValueError("capture repeats must be positive")
    with csv_path.open(encoding="utf-8-sig", newline="") as stream:
        rows = sorted(csv.DictReader(stream), key=lambda r: float(r["Total Time (ns)"]), reverse=True)
    durations = [float(row["Total Time (ns)"]) / (1e6 * repeats) for row in rows]
    total = sum(durations)
    if not math.isfinite(total) or total <= 0:
        raise ValueError("empty or invalid kernel trace")
    timed = latency_ms is not None and math.isfinite(latency_ms) and latency_ms > 0
    lines = [f"Nsight Systems: per forward (averaged over {repeats} forwards). "
             f"Summed captured kernels: {total:.5g} ms."]
    if timed:
        lines.append(f"Separate benchmark: {latency_ms:.5g} ms/forward. "
                     f"Kernel sum/benchmark: {total / latency_ms:.1%}. "
                     f"Benchmark minus sum: {latency_ms - total:+.5g} ms. "
                     "Gap is approximate: missing graph nodes, copies, host gaps, overlap or "
                     "profiling overhead can affect it. Ratios can exceed 100%.")
    else:
        lines.append("Benchmark unavailable. Captured shares alone cannot establish end-to-end cost.")
    for row, ms in zip(rows, durations):
        name = row["Name"]
        if "direct_copy_kernel" in name:
            name = "ATen direct_copy_kernel"
        launches = int(row["Instances"]) / repeats
        ratio = f"{ms / latency_ms:.2%} of benchmark (est.), " if timed else ""
        lines.append(f"{name}: {launches:g} launches/forward, {ms:.5g} ms/forward, "
                     f"{ratio}{ms / total:.2%} of captured sum, "
                     f"{float(row['Avg (ns)']) / 1e6:.5g} ms/launch")
    return "\n".join(lines)


@lru_cache(maxsize=None)
def _graph_options(binary):
    try:
        help_text = subprocess.check_output([binary, "profile", "--help"], text=True,
                                            stderr=subprocess.STDOUT, timeout=10)
    except (OSError, subprocess.SubprocessError):
        return []
    return ["--cuda-graph-trace=node"] if "--cuda-graph-trace" in help_text else []


def profile_nsys(candidate, reference, device, output_dir, *, latency_ms=None):
    binary = shutil.which("nsys")
    if not binary:
        raise FileNotFoundError("nsys is not on PATH")
    output_dir.mkdir(parents=True, exist_ok=True)
    folder = Path(tempfile.mkdtemp(prefix="trace_", dir=output_dir)).resolve()
    base = folder / "kernel"
    env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(device))
    def run(cmd):
        with (folder / "nsys.log").open("a") as log:
            subprocess.run(cmd, env=env, stdout=log, stderr=subprocess.STDOUT,
                           check=True, timeout=300)
    run([binary, "profile", "--trace=cuda", *_graph_options(binary), "--sample=none", "--cpuctxsw=none",
         "--capture-range=cudaProfilerApi", "--capture-range-end=stop", "-o", str(base),
         sys.executable, str(Path(__file__).with_name("bench_ref_inputs_template.py")),
         str(reference.resolve()), str(candidate.resolve()), "--capture-range", "--repeat", str(CAPTURE_REPEATS)])
    report = base.with_suffix(".nsys-rep")
    if not report.exists():
        importer = shutil.which("QdstrmImporter") or next(
            Path(binary).resolve().parent.parent.glob("*/QdstrmImporter"), None)
        if not importer:
            raise FileNotFoundError(f"Nsight importer unavailable; raw capture in {folder}")
        run([str(importer), "-i", str(base.with_suffix(".qdstrm")), "-o", str(report)])
    run([binary, "stats", "--report", "cuda_gpu_kern_sum", "--format", "csv",
         "--output", str(base), str(report)])
    return summarize(folder / "kernel_cuda_gpu_kern_sum.csv", repeats=CAPTURE_REPEATS, latency_ms=latency_ms)
