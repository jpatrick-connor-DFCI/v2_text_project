"""Numerically stable sampled Cox and independent full Breslow reference."""

import numpy as np
import torch


def sampled_cox_loss(log_risk, weights=None):
    """One case-first event group. Weights estimate a denominator, not an unbiased log loss."""
    if log_risk.ndim != 1 or log_risk.numel() == 0 or not torch.isfinite(log_risk).all():
        raise ValueError("log_risk must be a nonempty finite vector with the case first")
    if weights is None:
        weights = torch.ones_like(log_risk)
    weights = torch.as_tensor(weights, dtype=log_risk.dtype, device=log_risk.device)
    if weights.shape != log_risk.shape or not torch.isfinite(weights).all() or (weights <= 0).any():
        raise ValueError("Denominator weights must be positive and match log_risk")
    if weights[0].item() != 1.:
        raise ValueError("The case denominator weight must be one")
    return torch.logsumexp(log_risk + torch.log(weights), dim=0) - log_risk[0]


def check_group_weights(weights):
    """Host-side version of sampled_cox_loss's weight checks (no device sync)."""
    weights = np.asarray(weights, dtype=np.float64)
    if weights.ndim != 1 or not len(weights):
        raise ValueError("log_risk must be a nonempty finite vector with the case first")
    if not np.isfinite(weights).all() or (weights <= 0).any():
        raise ValueError("Denominator weights must be positive and match log_risk")
    if weights[0] != 1.:
        raise ValueError("The case denominator weight must be one")
    return weights


def grouped_sampled_cox_loss(log_risk, group_sizes, weights):
    """Per-group sampled_cox_loss for several case-first groups laid end to end (local adaptation).

    ``log_risk`` [N] holds the groups contiguously, sizes ``group_sizes`` (sum N); ``weights`` is the
    concatenation of each group's denominator weights. Returns the [G] vector of group losses,
    equal to ``sampled_cox_loss`` on each slice, from one padded logsumexp and no host sync.
    Finiteness of the scores is left to the caller (checked once per optimizer step).
    """
    sizes = np.asarray(group_sizes, dtype=np.int64)
    if log_risk.ndim != 1 or sizes.ndim != 1 or not len(sizes) or (sizes < 1).any() \
            or sizes.sum() != log_risk.numel():
        raise ValueError("group_sizes must be positive and cover log_risk exactly")
    w = np.concatenate([check_group_weights(part) for part in np.split(np.asarray(weights), np.cumsum(sizes)[:-1])])
    if len(w) != log_risk.numel():
        raise ValueError("Denominator weights must be positive and match log_risk")
    starts = np.concatenate([[0], np.cumsum(sizes)[:-1]])
    width = int(sizes.max())
    index = starts[:, None] + np.arange(width)[None, :]
    valid = np.arange(width)[None, :] < sizes[:, None]
    index = np.where(valid, index, 0)
    device = log_risk.device
    index_t = torch.as_tensor(index, device=device)
    valid_t = torch.as_tensor(valid, device=device)
    log_w = torch.as_tensor(np.log(w), dtype=log_risk.dtype, device=device)
    terms = (log_risk + log_w)[index_t]
    terms = terms.masked_fill(~valid_t, float("-inf"))
    return torch.logsumexp(terms, dim=1) - log_risk[torch.as_tensor(starts, device=device)]


def full_breslow_loss(log_risk, time, event):
    """Full fixed-landmark cohort, normalized by events; inclusive ties, no Efron.

    Sorting/cumulative denominators give O(N log N) work. Every tied event uses
    the denominator at the END of its equal-time block in descending time order.
    Returns differentiable zero when no events are present; evaluation reports NaN.
    """
    if log_risk.ndim != 1 or time.shape != log_risk.shape or event.shape != log_risk.shape:
        raise ValueError("Scores, times and events must be aligned vectors")
    if not torch.isfinite(log_risk).all() or not torch.isfinite(time).all():
        raise ValueError("Scores and observed times must be finite")
    if not ((event == 0) | (event == 1)).all():
        raise ValueError("event must be binary")
    n_events = event.sum()
    if n_events.item() == 0:
        return log_risk.sum() * 0.
    order = torch.argsort(time, descending=True)
    times, scores, events = time[order], log_risk[order], event[order].to(log_risk.dtype)
    _, counts = torch.unique_consecutive(times, return_counts=True)
    ends = torch.cumsum(counts, 0) - 1
    denominator = torch.logcumsumexp(scores, 0)[ends].repeat_interleave(counts)
    return ((denominator - scores) * events).sum() / n_events
