"""Member 5 (葛丰硕): garment-specific strategy ablations and final evaluation."""
import argparse
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from threadpoolctl import threadpool_limits
from config import ROOT
from experiments.complete_workflow import task_config, run_task


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--stage", choices=["validate", "refit", "test"], default="validate")
    p.add_argument("--output", type=Path, default=ROOT / "results/final")
    p.add_argument("--data-dir", type=Path, default=ROOT / "datasets/fashion")
    a = p.parse_args()
    with threadpool_limits(2):
        run_task(task_config(3, a.output, a.data_dir), a.stage)
