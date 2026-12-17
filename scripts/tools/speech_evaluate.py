import torch
from core.runs.plots import plot_confusion
from core.runs.evaluation import Search, embed
from metrics import PRECISION_K
from core.runs.report import CLASS_NAMES, write_table
from core.runs.run import load_trained

SPLIT = "val"
# The training setup whose audio encoder to look at.
MODEL_SETUP = "speech"


@torch.no_grad()
def main():
    # Speech -> caption metrics of the trained audio CNN, overall and per class, and the class confusion matrix; the image CNN is not used.
    run = load_trained(MODEL_SETUP)
    model, data = run.model, run.split(SPLIT)
    embeddings = embed(model, data, ("audio", "text"))
    search = Search(data, embeddings, "audio", "text")
    same_photo = Search(data, embeddings, "audio", "text", by_image=True)
    # own caption: a hit only for the clip's own caption; same photo: for any caption of the clip's photo.
    metrics_file = run.output_file("audio", f"{SPLIT}_speech_metrics.csv")
    print(f"wrote {write_table({SPLIT: {'own caption': search.metrics(), 'same photo': same_photo.metrics()}}, metrics_file, labels=('split', 'target'))}")

    output_file = run.output_file("audio", f"{SPLIT}_speech_confusion_matrix.png")
    plot_confusion(search.confusion(), [*CLASS_NAMES, "OTHER"], output_file, f"{SPLIT}: classes of each clip's top-{PRECISION_K} captions (speech -> caption)")
    print(f"wrote {output_file}")


if __name__ == "__main__":
    main()
