"""Every run under results/ in one table: its setup, encoders, and best val result (from run_config.json)."""

import json
import sys
from pathlib import Path

# Allow direct execution from the repository root: python3 tools/compare_runs.py.
if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

RESULTS_DIR = Path("results")


def read_configs():
    # Every run with a run_config.json, by folder; a run still in its first epoch has no "best val" yet.
    return [(file.parent, json.loads(file.read_text())) for file in sorted(RESULTS_DIR.rglob("run_config.json")) if "archive" not in file.parts]


def encoders(config):
    # e.g. "image plain_cnn, text bge_m3 (frozen)"
    return ", ".join(f"{modality} {spec['architecture']}" + (" (frozen)" if spec["frozen"] else "") for modality, spec in config["encoders"].items())


def main():
    configs = read_configs()
    if not configs:
        raise SystemExit(f"No run_config.json found under {RESULTS_DIR}")
    print(f"{'run':34} {'setup':22} {'encoders':58} {'epoch':>5}  best val (first search)")
    for folder, config in configs:
        best = config.get("best val")
        if best:
            search = "->".join(config["evaluate"][0])
            metrics = best[search]
            scores = f"{best['epoch']:>5}  {search} R@1/5/10 {metrics['R@1']:.1f}/{metrics['R@5']:.1f}/{metrics['R@10']:.1f}, median rank {metrics['median rank']:.0f}"
        else:
            scores = "    -  (no epoch yet)"
        print(f"{str(folder.relative_to(RESULTS_DIR)):34} {config['setup']:22} {encoders(config):58} {scores}")


if __name__ == "__main__":
    main()
