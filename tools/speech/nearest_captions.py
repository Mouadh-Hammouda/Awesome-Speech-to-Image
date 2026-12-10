import sys
from pathlib import Path

# Allow direct execution from the repository root: python3 tools/speech/nearest_captions.py.
if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import torch
from data_processing.dataset import Split
from training.evaluation import Search, embed
from training.model import device
from training.run import load_trained

SPLIT = "val"
# The training setup whose audio encoder to look at, e.g. speech_to_image_tuned.
MODEL_SETUP = "speech_to_caption"
COUNT = 10
ONLY_MISSES = False
TOP_K = 5
SEED = 0


@torch.no_grad()
def main():
    # For some clips: what was said, and the captions the clip lands closest to (✓ its own caption, ≈ another caption of the same photo).
    data = Split(SPLIT)
    embeddings = embed(load_trained(MODEL_SETUP), data, ("audio", "text"))
    search, same_photo = Search(data, embeddings, "audio", "text"), Search(data, embeddings, "audio", "text", by_image=True)
    ranks = search.ranks().cpu()
    candidates = (ranks > 1).nonzero().squeeze(1) if ONLY_MISSES else torch.arange(len(ranks))
    chosen = candidates[torch.randperm(len(candidates), generator=torch.Generator().manual_seed(SEED))[:COUNT]]
    print(f"{SPLIT}: {len(candidates):,} of {len(ranks):,} clips {'miss their own caption at rank 1' if ONLY_MISSES else 'in total'}; showing {len(chosen)}\n")
    queries = chosen.to(device)
    top_scores, top_rows = search.scores(queries).topk(TOP_K, dim=1)
    owns, photos = (each.is_own(queries).gather(1, top_rows).tolist() for each in (search, same_photo))
    for row, scores, items, own, photo in zip(chosen.tolist(), top_scores.tolist(), top_rows.tolist(), owns, photos):
        print(f"clip {row}, said: {data.texts[row]}   (own caption at rank {ranks[row]})")
        for rank, (score, item, is_own, is_photo) in enumerate(zip(scores, items, own, photo), start=1):
            mark = "✓" if is_own else "≈" if is_photo else " "
            print(f"  {mark} {rank}  {score:.3f}  {data.texts[item]}")
        print()


if __name__ == "__main__":
    main()
