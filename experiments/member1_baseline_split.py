"""Member 1: Task 1 plus split ratios; final ratio testing requires locked main models."""
import argparse
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from threadpoolctl import threadpool_limits
from config import ROOT
from experiments.complete_workflow import validate, task_config, ratios_validate, ratios_test


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--stage", choices=["baseline", "validate", "test"], default="baseline")
    p.add_argument("--output", type=Path, default=ROOT / "results/final")
    a = p.parse_args()
    with threadpool_limits(2):
        if a.stage == "baseline": validate(task_config(1, a.output))
        elif a.stage == "validate": ratios_validate(a.output)
        else: ratios_test(a.output)
