"""Run the ADAML DSPM preparation and review workflow from the command line."""
import argparse
from pathlib import Path

from .workflow import STAGES, Workflow


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("prepare", *STAGES, "import-annotations"))
    parser.add_argument("--workspace", type=Path, default=Path("workspace"))
    parser.add_argument("--limit", type=int, default=180)
    parser.add_argument("--enrich", type=int, default=60)
    parser.add_argument("--per-problem", type=int, default=10)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--refresh", action="store_true")
    parser.add_argument("--technical", action="store_true", help="Include at most eight vector dimensions in the inspection report.")
    parser.add_argument("--annotation-file", type=Path)
    parser.add_argument("--source", choices=("human", "provisional", "weak"), default="human")
    arguments = parser.parse_args()
    if not 1 <= arguments.limit <= 400 or not 0 <= arguments.enrich <= 250 or not 1 <= arguments.per_problem <= 20:
        parser.error("Use limit 1–400, enrich 0–250, and per-problem 1–20.")
    if not 0 <= arguments.seed <= 2**32 - 1:
        parser.error("Seed must fit an unsigned 32-bit integer.")
    if arguments.stage == "import-annotations" and not arguments.annotation_file:
        parser.error("Provide --annotation-file.")
    options = dict(vars(arguments))
    for key in ("workspace", "annotation_file"):
        if options[key] is not None:
            options[key] = str(options[key])
    stages = STAGES if arguments.stage == "prepare" else (arguments.stage.replace("-", "_"),)
    workflow = Workflow(arguments.workspace, options)
    workflow.run(stages)


if __name__ == "__main__":
    main()
