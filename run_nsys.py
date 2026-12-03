"""Capture a warmed-up CUDA timeline separately from benchmark timing."""
import csv
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile


def summarize(csv_path):
    with csv_path.open(encoding="utf-8-sig", newline="") as stream:
        rows = sorted(csv.DictReader(stream), key=lambda r: float(r["Total Time (ns)"]), reverse=True)
    if not rows:
        raise ValueError("empty kernel trace")
    lines = ["Nsight Systems CUDA trace (share of summed kernel time, not hardware counters):"]
    for row in rows[:5]:
        name = row["Name"]
        if "direct_copy_kernel" in name:
            name = "ATen direct_copy_kernel"
        lines.append(f"{name[:96]}: {row['Instances']} launches, "
                     f"{float(row['Avg (ns)']) / 1e6:.4f} ms/launch, {row['Time (%)']}%")
    return "\n".join(lines)


def profile_nsys(candidate, reference, device, output_dir):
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
    run([binary, "profile", "--trace=cuda", "--sample=none", "--cpuctxsw=none",
         "--capture-range=cudaProfilerApi", "--capture-range-end=stop", "-o", str(base),
         sys.executable, str(Path(__file__).with_name("bench_ref_inputs_template.py")),
         str(reference.resolve()), str(candidate.resolve()), "--capture-range", "--repeat", "10"])
    report = base.with_suffix(".nsys-rep")
    if not report.exists():
        importer = shutil.which("QdstrmImporter") or next(
            Path(binary).resolve().parent.parent.glob("*/QdstrmImporter"), None)
        if not importer:
            raise FileNotFoundError(f"Nsight importer unavailable; raw capture in {folder}")
        run([str(importer), "-i", str(base.with_suffix(".qdstrm")), "-o", str(report)])
    run([binary, "stats", "--report", "cuda_gpu_kern_sum", "--format", "csv",
         "--output", str(base), str(report)])
    return summarize(folder / "kernel_cuda_gpu_kern_sum.csv")
