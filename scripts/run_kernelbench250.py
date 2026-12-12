"""Run a full KernelBench comparison using the repository's normal CLI."""
import argparse
import json
import os
import shlex
import subprocess
import sys
from pathlib import Path
from tempfile import mkdtemp

ROOT = Path(__file__).resolve().parents[1]
LEVELS = [(1, "single", 100), (2, "fusion", 100), (3, "network", 50)]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("egg2", "egg", "both"), default="egg2")
    parser.add_argument("--gpu", default="NVIDIA RTX PRO 5000 72GB Blackwell")
    parser.add_argument("--device", type=int, default=0)
    parser.add_argument("--profiler", choices=("nsys", "ncu", "auto"), default="nsys",
                        help="Profiler for every task and experiment group (default: nsys)")
    parser.add_argument("--no_adaptive_seeds", action="store_true", help="Use parallel fixed seeds for EGG 2.0")
    parser.add_argument("--no_early_stop", action="store_true", help="Disable Profile Agent stopping for EGG 2.0")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    if not args.dry_run and not os.environ.get("DASU_API_KEY"):
        parser.error("Set DASU_API_KEY before starting the benchmark")
    tasks = {}
    for level, _, count in LEVELS:
        directory = ROOT / "KernelBench" / f"level{level}"
        files = sorted(directory.glob("[0-9]*_*.py"), key=lambda p: int(p.name.split("_")[0]))
        if [int(p.name.split("_")[0]) for p in files] != list(range(1, count + 1)):
            raise SystemExit(f"Unexpected task IDs in {directory}; expected 1 through {count}")
        tasks[level] = files

    out = ROOT / "run" / "kernelbench250"
    if not args.dry_run:
        out.mkdir(parents=True, exist_ok=True)
        out = Path(mkdtemp(prefix="run-", dir=out))
    modes = ("egg", "egg2") if args.mode == "both" else (args.mode,)
    coverage = []
    for mode in modes:
        for level, kind, count in LEVELS:
            dest = out / mode / f"level{level}"
            cmd = [sys.executable, "main.py", str(tasks[level][0].parent),
                   "--start_idx", "1", "--end_idx", str(count), "--model", kind,
                   "--server_type", "dasu", "--model_name", "gpt-6.2-sol",
                   "--gpu", args.gpu, "--device", str(args.device), "--num_steps", "3",
                   "--profiler", args.profiler, "--warmup", "5", "--repeat", "20", "--tol", "0.01", "--rtol", "0.01",
                   "--work_dir", str(dest)]
            if mode == "egg":
                cmd.extend(["--no_joint_tuning", "--no_restructure"])
            else:
                if args.no_adaptive_seeds:
                    cmd.append("--no_adaptive_seeds")
                if args.no_early_stop:
                    cmd.append("--no_early_stop")
            print(f"[{mode}, level {level}, {count} tasks] {shlex.join(cmd)}", flush=True)
            if args.dry_run:
                continue
            subprocess.run(cmd, cwd=ROOT, check=True)
            summary, = dest.glob("*/summary.json")
            rows = json.loads(summary.read_text())["tasks"]
            if [Path(row["task"]).name for row in rows] != [p.name for p in tasks[level]]:
                raise SystemExit(f"Task coverage mismatch in {summary}")
            failures = [row["task"] for row in rows if not row["best_runnable"]]
            coverage.append(dict(mode=mode, level=level, tasks=count, runnable=count-len(failures),
                                 failed_tasks=failures, summary=str(summary.relative_to(out))))
            (out / "coverage.json").write_text(json.dumps(coverage, indent=2))
    if not args.dry_run:
        print(f"Results: {out / 'coverage.json'}", flush=True)
        return int(any(batch["failed_tasks"] for batch in coverage))
    return 0


if __name__ == "__main__":
    sys.exit(main())
