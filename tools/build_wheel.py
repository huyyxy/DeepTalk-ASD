"""Build the PyPI wheel from a clean staging directory with verified default models (Python 3.11+)."""

import argparse
import re
import shutil
import subprocess
import sys
import tempfile
import tomllib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src/deeptalk_asd"))
from model_manager import DEFAULT_MODELS, ensure_model


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tag", help="Require a tag matching the project version")
    parser.add_argument("--outdir", type=Path, default=ROOT / "dist")
    args = parser.parse_args()
    version = tomllib.loads((ROOT / "pyproject.toml").read_text())["project"]["version"]
    tag = f"v{version}"
    if args.tag is not None and args.tag != tag:
        parser.error(f"Expected tag {tag}, got {args.tag}")

    def absolute_link(match):
        path = match[1]
        kind = "raw" if path.endswith((".gif", ".png")) else "blob"
        return f"](https://github.com/huyyxy/DeepTalk-ASD/{kind}/{tag}/{path})"

    with tempfile.TemporaryDirectory() as tmp:
        stage = Path(tmp)
        for filename in ("LICENSE", "pyproject.toml", "setup.py"):
            shutil.copyfile(ROOT / filename, stage / filename)
        readme = (ROOT / "README.md").read_text(encoding="utf-8")
        (stage / "README.md").write_text(
            re.sub(r"\]\((?!https?://|#)([^)]+)\)", absolute_link, readme), encoding="utf-8"
        )
        package = stage / "src/deeptalk_asd"
        shutil.copytree(ROOT / "src/deeptalk_asd", package,
                        ignore=shutil.ignore_patterns("__pycache__", "bundled_models"))
        bundle = package / "bundled_models"
        bundle.mkdir()
        for name in DEFAULT_MODELS:
            shutil.copyfile(ensure_model(name, ROOT / "weights"), bundle / name)
        subprocess.run(
            [sys.executable, "-m", "build", "--wheel", "--outdir", str(args.outdir.resolve()), tmp],
            check=True,
        )


if __name__ == "__main__":
    main()
