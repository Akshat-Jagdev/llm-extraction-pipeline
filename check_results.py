"""Recompute the README scores from the saved model replies: python3 check_results.py"""
import json
from pathlib import Path
import bench_qwen

truth = {i: answer for i, _, answer in bench_qwen.cases()}
for name, expected in (("high", 48), ("off", 45)):
    rows = json.loads((Path(__file__).parent / "results" / f"ads-{name}.json").read_text())
    misses = {}
    for row in rows:
        got = {**row["data"], "other_language": (row["data"]["other_language"] or "").lower() or None}
        wrong = {k: f"got {got[k]}, expected {v}" for k, v in truth[row["id"]].items() if got[k] != v}
        if wrong: misses[row["id"]] = wrong
    print(f"thinking {name}: {len(rows) - len(misses)}/{len(rows)} adverts with all four fields right {misses}")
    assert len(rows) == 50 and len(rows) - len(misses) == expected
