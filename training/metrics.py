"""Retrieval metrics: of any search during training (search_metrics, summarise), and the detailed ones the tools print."""

import torch

RECALL_KS = (1, 5, 10)
PRECISION_K = 10
# People are in too many images to be informative.
NOT_AVERAGED = {"PEOPLE"}


def search_metrics(scores, is_own, query_classes, target_classes):
    # Per query, for one chunk of queries, given which targets are its own (the exact row when both are rows, else its image):
    # - the rank of its best own target (1 when nothing scores higher), the cosine to it, and the mean cosine to every other target;
    # - per class, the share of its top PRECISION_K targets that have the class, for class precision.
    own = scores.masked_fill(~is_own, float("-inf")).max(dim=1).values
    other = scores.masked_fill(is_own, 0).sum(dim=1) / (~is_own).sum(dim=1).clamp(min=1)
    rank = (scores > own[:, None]).sum(dim=1) + 1
    top_share = target_classes[scores.topk(min(PRECISION_K, scores.shape[1]), dim=1).indices].float().mean(dim=1)
    return rank, own, other, top_share, query_classes


def summarise(chunks, class_names):
    # The metrics of a whole search from the search_metrics of every chunk of queries; recall and precision in percent.
    rank, own, other, top_share, query_classes = (torch.cat(values) for values in zip(*chunks))
    metrics = {f"R@{k}": 100.0 * (rank <= k).float().mean().item() for k in RECALL_KS}
    metrics.update({"MRR": (1.0 / rank).mean().item(), "median rank": rank.float().median().item(), "own cos": own.mean().item(), "other cos": other.mean().item()})
    precisions = [top_share[query_classes[:, index], index].mean().item() for index, name in enumerate(class_names) if name not in NOT_AVERAGED and query_classes[:, index].any()]
    if precisions:
        metrics[f"class P@{PRECISION_K}"] = 100.0 * sum(precisions) / len(precisions)
    return metrics


def describe(metrics):
    return (
        "R@1/5/10 " + "/".join(f"{metrics[f'R@{k}']:.1f}" for k in RECALL_KS)
        + f" | MRR {metrics['MRR']:.3f} | median rank {metrics['median rank']:.0f}"
        + f" | cos own {metrics['own cos']:.3f} other {metrics['other cos']:.3f}"
        + (f" | class P@{PRECISION_K} {metrics[f'class P@{PRECISION_K}']:.1f}" if f"class P@{PRECISION_K}" in metrics else "")
    )


def recall(scores, is_match):
    # A hit if any match is among the query's top-k; is_match has the same shape as scores.
    hits = is_match.gather(1, scores.topk(max(RECALL_KS), dim=1).indices)
    return [100.0 * hits[:, :k].any(dim=1).float().mean().item() for k in RECALL_KS]


def ranking_metrics(scores, targets):
    # Recall@k, MRR and median rank when each query (a row of scores) has exactly one right item, at index targets[row].
    ranks = (scores > scores.gather(1, targets[:, None])).sum(dim=1) + 1
    metrics = {f"R@{k}": 100.0 * (ranks <= k).float().mean().item() for k in RECALL_KS}
    metrics["MRR"] = (1.0 / ranks).mean().item()
    metrics["median rank"] = ranks.float().median().item()
    return metrics


def class_precision(scores, query_classes, item_classes, class_names):
    # Per class, the share of its queries' top-k items that have the class, and that share over chance (lift).
    top_share = item_classes[scores.topk(PRECISION_K, dim=1).indices].float().mean(dim=1)
    metrics, precisions, lifts = {}, [], []
    for index, name in enumerate(class_names):
        queries = query_classes[:, index]
        if not queries.any():
            continue
        precision = top_share[queries, index].mean().item()
        lift = precision / item_classes[:, index].float().mean().item()
        metrics[f"class P@{PRECISION_K} {name}"] = 100.0 * precision
        metrics[f"class lift@{PRECISION_K} {name}"] = lift
        if name not in NOT_AVERAGED:
            precisions.append(100.0 * precision)
            lifts.append(lift)
    metrics[f"class P@{PRECISION_K}"] = sum(precisions) / len(precisions)
    metrics[f"class lift@{PRECISION_K}"] = sum(lifts) / len(lifts)
    return metrics


def class_confusion(query_embeddings, target_embeddings, query_main_classes, target_main_classes, class_count, chunk_size=2048):
    # Row c: for the queries whose image has main class c, the share (%) of their top-k targets in each class.
    top_classes = torch.cat([target_main_classes[(query_embeddings[start:start + chunk_size] @ target_embeddings.T).topk(PRECISION_K, dim=1).indices] for start in range(0, len(query_embeddings), chunk_size)])
    matrix = torch.zeros(class_count, class_count)
    for index in range(class_count):
        retrieved = top_classes[query_main_classes == index].flatten()
        if len(retrieved):
            matrix[index] = 100.0 * torch.bincount(retrieved, minlength=class_count).float().cpu() / len(retrieved)
    return matrix
