import sys
from pathlib import Path

# Allow direct execution from the repository root: python3 tools/speech/evaluate.py.
if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import torch
from common import CLASSES
from data_processing.dataset import Split
from tools.plots import plot_confusion
from training.model import device
from training.run import load_trained
from training.metrics import NOT_AVERAGED, PRECISION_K, RECALL_KS, class_confusion, class_precision, ranking_metrics, recall

SPLIT = "val"
# The training setup whose audio encoder to look at, e.g. speech_to_image_tuned.
MODEL_SETUP = "speech_to_caption"


@torch.no_grad()
def main():
    # Speech -> caption metrics of the trained audio CNN, overall and per class, and the class confusion matrix; the image CNN is not used.
    data, model = Split(SPLIT), load_trained(MODEL_SETUP)
    audio = model.embed_all("audio", data)
    captions, caption_images = data.captions.to(device), data.caption_images.to(device)
    scores = audio @ captions.T
    rows = torch.arange(len(captions), device=device)
    own = ranking_metrics(scores, rows)
    same_photo = recall(scores, caption_images[:, None] == caption_images[None])
    clip_classes = data.image_classes.to(device)[caption_images]
    classes = class_precision(scores, clip_classes, clip_classes, list(CLASSES))

    print(f"{SPLIT}: {len(captions):,} clips; each ranks the {len(captions):,} caption vectors of the split\n")
    print(f"{'':<14}{'R@1':>7}{'R@5':>7}{'R@10':>7}{'MRR':>7}{'median rank':>13}")
    print(f"{'own caption':<14}" + "".join(f"{own[f'R@{k}']:>7.1f}" for k in RECALL_KS) + f"{own['MRR']:>7.3f}{own['median rank']:>13.0f}")
    print(f"{'same photo':<14}" + "".join(f"{value:>7.1f}" for value in same_photo) + "   (a hit if any caption of the clip's photo is in the top k)")
    print(f"\nmean cosine to the own caption vector: {(audio * captions).sum(dim=1).mean().item():.3f}\n")

    print(f"{'class':<10}{'clips':>7}{'R@1':>7}{f'P@{PRECISION_K}':>8}{f'lift@{PRECISION_K}':>9}   (P@{PRECISION_K}: share of the top {PRECISION_K} captions whose photo has the class too)")
    for index, name in enumerate(CLASSES):
        chosen = clip_classes[:, index]
        if chosen.any():
            note = "   not in the averages" if name in NOT_AVERAGED else ""
            print(f"{name:<10}{int(chosen.sum()):>7}{ranking_metrics(scores[chosen], rows[chosen])['R@1']:>7.1f}{classes[f'class P@{PRECISION_K} {name}']:>8.1f}{classes[f'class lift@{PRECISION_K} {name}']:>9.1f}{note}")
    print(f"{'average':<10}{'':>14}{classes[f'class P@{PRECISION_K}']:>8.1f}{classes[f'class lift@{PRECISION_K}']:>9.1f}")

    class_names = [*CLASSES, "OTHER"]
    clip_main_classes = data.image_main_classes.to(device)[caption_images]
    output_file = model.sources["audio"].with_name(f"{SPLIT}_speech_confusion_matrix.png")
    plot_confusion(class_confusion(audio, captions, clip_main_classes, clip_main_classes, len(class_names)), class_names, output_file, f"{SPLIT}: classes of each clip's top-{PRECISION_K} captions (speech -> caption)")
    print(f"\nwrote {output_file}")


if __name__ == "__main__":
    main()
