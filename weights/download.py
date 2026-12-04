"""Fetch verified DeepTalk-ASD weights from the pinned Hugging Face snapshot."""

import argparse
import sys
from pathlib import Path

WEIGHTS = Path(__file__).resolve().parent
ROOT = WEIGHTS.parent
# Import the standalone stdlib manager without loading the inference package.
sys.path.insert(0, str(ROOT / "src" / "deeptalk_asd"))
from model_manager import DEFAULT_MODELS, EXPORT_CHECKPOINT, MODEL_REGISTRY, WEB_MODELS, ensure_model


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--web", action="store_true", help="download the four browser models")
    group.add_argument("--export", action="store_true", help="download the LR-ASD export checkpoint")
    group.add_argument("--all", action="store_true", help="include optional voice models and export checkpoint")
    group.add_argument("--model", choices=MODEL_REGISTRY, action="append", help="select a file by name (repeatable)")
    args = parser.parse_args()
    names = DEFAULT_MODELS
    if args.web:
        names = WEB_MODELS
    elif args.export:
        names = [EXPORT_CHECKPOINT]
    elif args.all:
        names = MODEL_REGISTRY
    elif args.model:
        names = args.model

    for name in names:
        directory = ROOT / "tools/lrasd_export/weights" if name == EXPORT_CHECKPOINT else WEIGHTS
        print(f"Checking {name}", flush=True)
        print(ensure_model(name, directory))


if __name__ == "__main__":
    main()
