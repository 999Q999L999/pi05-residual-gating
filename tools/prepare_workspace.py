"""Stage the original, flat experiment scripts in a new Linux run directory."""
import argparse
import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
GROUPS = ("method", "training", "evaluation", "data_prep", "simulation", "baselines", "reports")

def stage(dest):
    sources = [p for group in GROUPS for p in (ROOT / group).glob("*.py")]
    if len({p.name for p in sources}) != len(sources):
        raise ValueError("Duplicate experiment filename")
    dest.mkdir(parents=True, exist_ok=True)
    if any(dest.iterdir()):
        raise FileExistsError("Choose an empty run directory to avoid overwriting artifacts")
    for p in sources:
        shutil.copyfile(p, dest / p.name)
    print(f"Prepared {len(sources)} scripts in {dest.resolve()}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    stage(parser.parse_args().directory)
