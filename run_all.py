"""Top-level reproducible CLI driver for am-opt-steels."""
from __future__ import annotations

import argparse
import os
import subprocess
import sys

STAGE_MAP = {
    "audit": ["experiments/00_audit_raw_data.py"],
    "curate": ["src/data_ingestion.py", "src/featurization.py"],
    "eda": ["experiments/01_eda_energy_density.py"],
    "models": ["experiments/02_surrogate_benchmark.py"],
    "bo": ["experiments/03_constrained_bo.py"],
    "interpret": ["experiments/04_interpretability.py"],
}


def run_stage(scripts: list[str]) -> None:
    env = os.environ.copy()
    env["PYTHONPATH"] = os.getcwd()
    env["MPLBACKEND"] = "Agg"
    for script in scripts:
        print(f"\n>>> Running {script}", flush=True)
        res = subprocess.run([sys.executable, script], env=env)
        if res.returncode != 0:
            raise SystemExit(f"Stage script failed ({res.returncode}): {script}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Execute am-opt-steels pipeline stages.")
    parser.add_argument(
        "--stage",
        choices=["all", "audit", "curate", "eda", "models", "bo", "interpret"],
        default="all",
    )
    args = parser.parse_args()
    if args.stage == "all":
        for key in ["audit", "curate", "eda", "models", "bo", "interpret"]:
            run_stage(STAGE_MAP[key])
    else:
        run_stage(STAGE_MAP[args.stage])


if __name__ == "__main__":
    main()
