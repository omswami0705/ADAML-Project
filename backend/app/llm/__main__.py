"""Build the Local LLM Inspector from the current ADAML workspace evidence."""
import asyncio
from argparse import ArgumentParser

from ..core.config import Settings
from .report import create_report


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--prune-expired", action="store_true", help="Remove expired managed LLM invocation artifacts before generating the report.")
    print(asyncio.run(create_report(Settings(), parser.parse_args().prune_expired)))
