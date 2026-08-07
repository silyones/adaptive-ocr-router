"""Relaunch build_router_dataset.py until the worklist is exhausted.

Each child process stops after --max-images-per-run images (exit code 42)
so the OS can reclaim fragmented RAM between batches. This wrapper loops
until the child exits 0 (done) or a real failure.
"""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BUILDER = Path(__file__).resolve().parent / "build_router_dataset.py"
RESTART_EXIT_CODE = 42


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Loop build_router_dataset.py in short-lived subprocesses until done. "
            "Forwards the same flags as the builder."
        )
    )
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--output", type=Path, default=None)
    parser.add_argument("--checkpoint-every", type=int, default=50)
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Pass --resume to every child (recommended for continued builds).",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help=(
            "Pass --force only on the first child launch to wipe the output CSV, "
            "then auto --resume on subsequent batch relaunches."
        ),
    )
    parser.add_argument("--engines", type=str, default="tesseract,paddle,trocr")
    parser.add_argument("--error-log", type=Path, default=None)
    parser.add_argument(
        "--dataset",
        type=str,
        default="iam",
        choices=("iam", "custom"),
        help='Forwarded to builder: "iam" or "custom" (default: iam).',
    )
    parser.add_argument(
        "--max-images-per-run",
        type=int,
        default=300,
        help="Forwarded to each child (default: 300).",
    )
    args = parser.parse_args()

    launch = 0
    # First launch: honor --force (fresh wipe). Later launches always --resume.
    use_force = bool(args.force)
    force_resume = bool(args.resume) and not use_force

    while True:
        launch += 1
        cmd: list[str] = [
            sys.executable,
            str(BUILDER),
            "--dataset",
            args.dataset,
            "--max-images-per-run",
            str(args.max_images_per_run),
            "--checkpoint-every",
            str(args.checkpoint_every),
            "--engines",
            args.engines,
        ]
        if args.limit is not None:
            cmd.extend(["--limit", str(args.limit)])
        if args.output is not None:
            cmd.extend(["--output", str(args.output)])
        if args.error_log is not None:
            cmd.extend(["--error-log", str(args.error_log)])
        if use_force:
            cmd.append("--force")
        elif force_resume:
            cmd.append("--resume")

        print(
            f"\n=== run_until_done: launch #{launch} "
            f"(force={use_force}, resume={force_resume and not use_force}, "
            f"max_images_per_run={args.max_images_per_run}) ===\n"
            f"cmd: {' '.join(cmd)}\n",
            flush=True,
        )
        result = subprocess.run(cmd, cwd=str(ROOT))

        # Never re-force after the first child — that would wipe checkpoints.
        use_force = False

        if result.returncode == RESTART_EXIT_CODE:
            print(
                f"=== run_until_done: child exit {RESTART_EXIT_CODE} "
                f"(batch complete) — relaunching fresh process ===",
                flush=True,
            )
            force_resume = True
            continue

        if result.returncode == 0:
            print(
                f"=== run_until_done: finished after {launch} launch(es) "
                f"(child exit 0) ===",
                flush=True,
            )
            raise SystemExit(0)

        print(
            f"=== run_until_done: child failed with exit {result.returncode} "
            f"after {launch} launch(es) — stopping ===",
            flush=True,
        )
        raise SystemExit(result.returncode)


if __name__ == "__main__":
    main()
