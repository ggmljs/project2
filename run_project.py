"""Run the complete project. Use a NEW --output to reproduce after final testing."""
import argparse
from pathlib import Path
from threadpoolctl import threadpool_limits
from config import ROOT
from experiments.complete_workflow import task_config, run_task, ratios_validate, ratios_test


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--stage", choices=["validate", "refit", "test", "report", "all"], default="all")
    p.add_argument("--output", type=Path, default=ROOT / "results/final")
    p.add_argument("--data-dir", type=Path, default=ROOT / "datasets/fashion")
    args = p.parse_args()
    with threadpool_limits(limits=2):
        if args.stage in ("validate", "all"):
            for task in (1, 2, 3):
                run_task(task_config(task, args.output, args.data_dir), "validate")
            ratios_validate(args.output, args.data_dir)
        if args.stage in ("refit", "all"):
            for task in (2, 3):
                run_task(task_config(task, args.output, args.data_dir), "refit")
        if args.stage in ("test", "all"):
            for task in (2, 3):
                run_task(task_config(task, args.output, args.data_dir), "test")
            ratios_test(args.output, args.data_dir)
        if args.stage in ("report", "all"):
            from reporting import build_report
            build_report(args.output)


if __name__ == "__main__":
    main()
