"""Only the objectives used by the three-stage F pipeline."""
import torch
from torch.nn import functional as F


def supcon(features, labels, temperature=.07):
    """Two-view supervised contrastive loss (all anchors).

    Adapted from SupContrast, Copyright (c) 2020 Yonglong Tian,
    BSD-2-Clause; see licenses/SupContrast-LICENSE.
    """
    batch, views, _ = features.shape
    if views != 2 or labels.numel() != batch:
        raise ValueError("Expected features=[B,2,D] and labels=[B].")
    labels = labels.contiguous().view(-1, 1)
    mask = torch.eq(labels, labels.T).float().to(features.device)
    contrast = torch.cat(torch.unbind(features, dim=1), dim=0)
    logits = torch.div(torch.matmul(contrast, contrast.T), temperature)
    logits = logits - torch.max(logits, dim=1, keepdim=True)[0].detach()
    mask = mask.repeat(views, views)
    off_diagonal = torch.scatter(torch.ones_like(mask), 1,
        torch.arange(batch * views, device=features.device).view(-1, 1), 0)
    mask = mask * off_diagonal
    log_probability = logits - torch.log((torch.exp(logits) * off_diagonal).sum(1, keepdim=True))
    positive = (mask * log_probability).sum(1) / mask.sum(1)
    return (-(temperature / .07) * positive).view(views, batch).mean()


def confuse_n2w(logits, labels, gamma=2.0, coefficient=2.0, true_boost=1.5):
    ce = F.cross_entropy(logits, labels, reduction="none")
    pt = torch.exp(-torch.clamp(ce, max=80))
    loss = ((1.0 - pt) ** gamma) * ce
    loss = torch.where(labels == 2, loss * true_boost, loss)
    p_wake = torch.softmax(logits, dim=-1)[:, [0]].sum(dim=-1)
    loss = loss + coefficient * p_wake * (labels == 2).to(loss.dtype)
    return loss.mean()
