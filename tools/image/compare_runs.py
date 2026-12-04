"""Every image run under results/ in one table: its architecture, what was changed, and its best val result (from run_config.json)."""

import json
import sys
from pathlib import Path

# Allow direct execution from the repository root: python3 tools/image/compare_runs.py.
if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from common import RESULTS_DIR


def read_configs():
    # Every run folder with a run_config.json, named by its folder (copies included), best val R@1 first; a run still training has no "best val" until its first epoch.
    configs = [{**json.loads(file.read_text()), "run": file.parent.name} for file in RESULTS_DIR.parent.glob("image_to_caption*/run_config.json")]
    return sorted(configs, key=lambda config: -config.get("best val", {}).get("t2i R@1", -1))


def short_architecture(config):
    # e.g. "plain CNN 32/64/256/512, 128 px, 1.48M"
    architecture = config["architecture"]
    name = "ResNet-style" if architecture["name"].startswith("ResNet") else "plain CNN"
    channels = "/".join(str(channel) for channel in architecture["channels"])
    extra = "".join(f", dilations {tuple(value)}" for key, value in architecture.items() if key.startswith("dilations") and value != [1, 1])
    extra += f", drop path {architecture['drop path']}" if "drop path" in architecture else ""
    extra += f", {architecture['convs per block']} convs/block" if architecture.get("convs per block", 1) > 1 else ""
    extra += ", MLP head" if "MLP" in architecture.get("head", "") else ""
    return f"{name} {channels}{extra}, {architecture['input'].split()[0]} px, {architecture['parameters'] / 1e6:.2f}M"


def short_training(config):
    # e.g. "wd 1.0, one-sided, crop 0.15"
    training = config["training"]
    loss = "symmetric" if "averaged" in training["loss"] else "one-sided"
    soft = f", soft {training['soft target weight']}" if training.get("soft target weight") else ""
    crop = training["augmentation"].split("min area ")[1].split(")")[0]
    return f"wd {training['weight decay']}, {loss}, crop {crop}{soft}, {config['architecture']['output']}-d"


def main():
    configs = read_configs()
    if not configs:
        raise SystemExit(f"No run_config.json found under {RESULTS_DIR.parent}")
    print(f"{'run':42} {'architecture':62} {'training':48} {'epoch':>5} {'t2i R@1':>8} {'R@5':>6} {'R@10':>6} {'i2t R@1':>8}")
    for config in configs:
        best = config.get("best val", {})
        scores = f"{best['epoch']:>5} {best['t2i R@1']:>8.2f} {best['t2i R@5']:>6.2f} {best['t2i R@10']:>6.2f} {best['i2t R@1']:>8.2f}" if best else "  (no epoch yet)"
        print(f"{config['run']:42} {short_architecture(config):62} {short_training(config):48} {scores}")


if __name__ == "__main__":
    main()
