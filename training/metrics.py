"""Retrieval metrics from caption embeddings, image embeddings, and which image each caption belongs to."""

import torch

RECALL_KS = (1, 5, 10)
PRECISION_K = 10
# People are in too many images to be informative.
NOT_AVERAGED = {"PEOPLE"}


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


def effective_rank(embeddings):
    # exp(entropy) of the singular values: dimensions really used (near 1 means collapse).
    singular_values = torch.linalg.svdvals((embeddings - embeddings.mean(dim=0)).cpu())
    shares = singular_values / singular_values.sum()
    return torch.exp(-(shares * shares.clamp_min(1e-12).log()).sum()).item()


def class_confusion(caption_embeddings, image_embeddings, caption_images, image_main_classes, class_count):
    # Row c: for the captions of class c images, the share (%) of their top-k images in each class.
    top_classes = image_main_classes[(caption_embeddings @ image_embeddings.T).topk(PRECISION_K, dim=1).indices]
    query_classes = image_main_classes[caption_images]
    matrix = torch.zeros(class_count, class_count)
    for index in range(class_count):
        retrieved = top_classes[query_classes == index].flatten()
        if len(retrieved):
            matrix[index] = 100.0 * torch.bincount(retrieved, minlength=class_count).float().cpu() / len(retrieved)
    return matrix


def retrieval_metrics(caption_embeddings, image_embeddings, caption_images, image_classes, class_names):
    # Recall in both directions, matching vs non-matching cosine, and class precision.
    scores = caption_embeddings @ image_embeddings.T
    is_match = caption_images[:, None] == torch.arange(len(image_embeddings), device=scores.device)
    metrics = {}

    for k, value in zip(RECALL_KS, recall(scores, is_match)):
        metrics[f"t2i R@{k}"] = value
    for k, value in zip(RECALL_KS, recall(scores.T, is_match.T)):
        metrics[f"i2t R@{k}"] = value

    true_scores = scores.gather(1, caption_images[:, None])
    ranks = (scores > true_scores).sum(dim=1) + 1
    metrics["t2i MRR"] = (1.0 / ranks).mean().item()
    metrics["t2i median rank"] = ranks.float().median().item()

    metrics["t2i pos cos"] = true_scores.mean().item()
    metrics["t2i neg cos"] = ((scores.sum() - true_scores.sum()) / (scores.numel() - len(scores))).item()
    metrics["image effective rank"] = effective_rank(image_embeddings)

    metrics.update(class_precision(scores, image_classes[caption_images], image_classes, class_names))
    return metrics
