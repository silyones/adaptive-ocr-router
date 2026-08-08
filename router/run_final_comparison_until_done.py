"""Relaunch evaluate_final_comparison.py until the full test set is done.

Mirrors router/run_until_done.py: child exits 42 when --max-images-per-run
caps a batch; exit 0 means finished.
"""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--max-images-per-run", type=int, default=100)
    parser.add_argument("--checkpoint-every", type=int, default=50)
    parser.add_argument("--closeness-threshold", type=float, default=0.05)
    parser.add_argument("--similarity-threshold", type=float, default=0.6)
    args, extra = parser.parse_known_args()

    launch = 0
    while True:
        launch += 1
        cmd = [
            sys.executable,
            str(ROOT / "router" / "evaluate_final_comparison.py"),
            "--resume",
            f"--max-images-per-run={args.max_images_per_run}",
            f"--checkpoint-every={args.checkpoint_every}",
            f"--closeness-threshold={args.closeness_threshold}",
            f"--similarity-threshold={args.similarity_threshold}",
            *extra,
        ]
        print(f"\n=== launch #{launch}: {' '.join(cmd)} ===\n", flush=True)
        proc = subprocess.run(cmd, cwd=str(ROOT))
        if proc.returncode == 0:
            print(f"Finished after {launch} launch(es).")
            return
        if proc.returncode == 42:
            print(f"Launch #{launch} hit max-images; restarting...")
            continue
        raise SystemExit(proc.returncode)


if __name__ == "__main__":
    main()
