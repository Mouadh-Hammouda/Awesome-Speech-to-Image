import sys
from pathlib import Path

# Allow direct execution from the repository root: python3 tools/speech/evaluate.py.
if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import torch
from common import CLASSES
from data_processing.dataset import Split
from tools.plots import plot_confusion
from training.evaluation import NOT_AVERAGED, PRECISION_K, RECALL_KS, Search, embed
from training.model import load_trained

SPLIT = "val"
# The training setup whose audio encoder to look at, e.g. speech_to_image_tuned.
MODEL_SETUP = "speech_to_caption"


@torch.no_grad()
def main():
    # Speech -> caption metrics of the trained audio CNN, overall and per class, and the class confusion matrix; the image CNN is not used.
    data, model = Split(SPLIT), load_trained(MODEL_SETUP)
    embeddings = embed(model, data, ("audio", "text"))
    search = Search(data, embeddings, "audio", "text")
    own = search.metrics(per_class=True)
    same_photo = Search(data, embeddings, "audio", "text", by_image=True).metrics()
    clips = data.count("audio")

    print(f"{SPLIT}: {clips:,} clips; each ranks the {clips:,} caption vectors of the split\n")
    print(f"{'':<14}{'R@1':>7}{'R@5':>7}{'R@10':>7}{'MRR':>7}{'median rank':>13}")
    print(f"{'own caption':<14}" + "".join(f"{own[f'R@{k}']:>7.1f}" for k in RECALL_KS) + f"{own['MRR']:>7.3f}{own['median rank']:>13.0f}")
    print(f"{'same photo':<14}" + "".join(f"{same_photo[f'R@{k}']:>7.1f}" for k in RECALL_KS) + "   (a hit if any caption of the clip's photo is in the top k)")
    print(f"\nmean cosine to the own caption vector: {own['own cos']:.3f}\n")

    print(f"{'class':<10}{'clips':>7}{'R@1':>7}{f'P@{PRECISION_K}':>8}{f'lift@{PRECISION_K}':>9}   (P@{PRECISION_K}: share of the top {PRECISION_K} captions whose photo has the class too)")
    for name in CLASSES:
        if f"{name} queries" in own:
            note = "   not in the averages" if name in NOT_AVERAGED else ""
            print(f"{name:<10}{own[f'{name} queries']:>7}{own[f'{name} R@1']:>7.1f}{own[f'{name} P@{PRECISION_K}']:>8.1f}{own[f'{name} lift@{PRECISION_K}']:>9.1f}{note}")
    print(f"{'average':<10}{'':>14}{own[f'class P@{PRECISION_K}']:>8.1f}{own[f'class lift@{PRECISION_K}']:>9.1f}")

    output_file = model.sources["audio"].with_name(f"{SPLIT}_speech_confusion_matrix.png")
    plot_confusion(search.confusion(), [*CLASSES, "OTHER"], output_file, f"{SPLIT}: classes of each clip's top-{PRECISION_K} captions (speech -> caption)")
    print(f"\nwrote {output_file}")


if __name__ == "__main__":
    main()
