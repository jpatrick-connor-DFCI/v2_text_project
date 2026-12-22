"""Concordance for fixed predictions under patient resampling."""
import numpy as np

PAIR_CHUNK = 512


def pair_weighted_concordance(
    time: np.ndarray, event: np.ndarray, risks: np.ndarray, weights: np.ndarray,
    blocks: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, int]:
    """Harrell's C numerators and comparable-pair totals within blocks, under patient weights.

    `risks` is (n_models, n); `weights` is (n_weightings, n) patient multiplicities
    (a row of ones gives the ordinary counts; bootstrap counts give a resample).
    Only pairs within one block are compared. As in sksurv, (i, j) is comparable
    when i has an event and T_j > T_i, or T_j == T_i and j is censored; it adds
    w_i * w_j to the pair total and to the numerator when risk_i > risk_j (half
    when tied). Returns numerators (n_weightings, n_models), pair totals
    (n_weightings,) and the number of blocks with any comparable pair.
    """
    numerators = np.zeros((weights.shape[0], risks.shape[0]))
    pairs = np.zeros(weights.shape[0])
    n_blocks = 0
    for block in np.unique(blocks):
        idx = np.flatnonzero(blocks == block)
        t, e, r, w = time[idx], event[idx], risks[:, idx], weights[:, idx]
        block_pairs = 0
        cases = np.flatnonzero(e)
        for start in range(0, len(cases), PAIR_CHUNK):
            i = cases[start:start + PAIR_CHUNK]
            comparable = (t[None, :] > t[i, None]) | ((t[None, :] == t[i, None]) & ~e[None, :])
            block_pairs += int(comparable.sum())
            pairs += (w[:, i] * (w @ comparable.T)).sum(axis=1)
            for k in range(r.shape[0]):
                ri, rj = r[k, i, None], r[k, None, :]
                score = comparable * ((ri > rj) + 0.5 * (ri == rj))
                numerators[:, k] += (w[:, i] * (w @ score.T)).sum(axis=1)
        n_blocks += int(block_pairs > 0)
    return numerators, pairs, n_blocks
