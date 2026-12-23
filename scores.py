"""Audit the published test panel using Python's standard library."""
from pathlib import Path
import csv

root = Path(__file__).parent
path = root / "results/seven_test.csv"
if not path.exists():
    path = root / "results/six_test.csv"
with path.open(encoding="utf-8", newline="") as f:
    rows = list(csv.DictReader(f))
tasks = "CoffeeSetupMug OpenDrawer CloseFridge TurnOnSinkFaucet PickPlaceCounterToCabinet".split()
keys = {(t, str(i)) for t in tasks for i in range(400, 410)}
assert len(rows) == 50 and {(r["task"], r["episode"]) for r in rows} == keys
for name in list(rows[0])[2:]:
    assert all(r[name] in ("0", "1") for r in rows)
    counts = [sum(int(r[name]) for r in rows if r["task"] == t) for t in tasks]
    print(f"{name:22} {counts}  {sum(counts):2}/50  {2*sum(counts):2}%")
for clip in (root / "media").glob("*.mp4"):
    task, episode = clip.stem.split("-")
    assert any((r["task"], r["episode"], r["dual1000"]) == (task, episode, "1") for r in rows)
assert len(list((root / "media").glob("*.mp4"))) == 5
