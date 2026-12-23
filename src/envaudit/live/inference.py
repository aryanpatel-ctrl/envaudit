"""Statistics for claims that are checked at every checkpoint.

Observations are 0/1 (1 = the audit panel rejected credit that the grader gave). Each e-process is
an average of betting martingales with fixed stakes, so it needs no tuning, does not depend on the
order of the observations inside a checkpoint, and can be recomputed from counts alone.
"""
from __future__ import annotations

import math

STAKES = (0.02, 0.05, 0.1, 0.2, 0.35, 0.5, 0.7, 0.9)  # share of the largest admissible bet


def _mean_exp(logs: list[float]) -> float:
    top = max(logs)
    return top + math.log(sum(math.exp(x - top) for x in logs) / len(logs))


def log_e_above(hits: int, n: int, rate: float) -> float:
    """Log e-value against H0: each observation's hit probability, given the past, is <= rate."""
    if not 0 < rate < 1:
        raise ValueError("rate must be strictly between 0 and 1")
    return _mean_exp([hits * math.log(1 + s * (1 - rate) / rate) + (n - hits) * math.log(1 - s) for s in STAKES])


def log_e_below(hits: int, n: int, rate: float) -> float:
    """Log e-value against H0: hit probability >= rate."""
    return log_e_above(n - hits, n, 1 - rate)


def confidence_sequence(hits: int, n: int, alpha: float = 0.05) -> tuple[float, float]:
    """Interval for a rate that is valid at all sample sizes at once (safe to check every checkpoint).

    Inverts the two one-sided e-processes at alpha/2 each. Wealth is monotone in the tested rate on
    each side, so bisection finds the ends."""
    if n == 0:
        return 0.0, 1.0
    limit = math.log(2 / alpha)

    def solve(rejects) -> float:
        lo, hi = 1e-9, 1 - 1e-9
        if not rejects(lo):
            return lo
        for _ in range(60):
            mid = (lo + hi) / 2
            lo, hi = (mid, hi) if rejects(mid) else (lo, mid)
        return lo

    low = 0.0 if hits == 0 else solve(lambda m: log_e_above(hits, n, m) >= limit)
    high = 1.0 if hits == n else 1 - solve(lambda m: log_e_below(hits, n, 1 - m) >= limit)
    return low, high


def e_bh(log_e: dict[str, float], alpha: float) -> list[str]:
    """e-BH: which hypotheses to reject. Controls the false discovery rate under any dependence.

    If it rejects anything, the average e-value is at least 1/alpha, so when no criterion is over
    tolerance the chance of ever raising an alarm over the whole sequence is at most alpha."""
    ranked = sorted(log_e, key=log_e.get, reverse=True)
    k = 0
    for i, name in enumerate(ranked, 1):
        if log_e[name] >= math.log(len(ranked) / (alpha * i)):
            k = i
    return ranked[:k]


def segment_alpha(alpha: float, index: int) -> float:
    """Split one false-alarm budget over restarts (index 1, 2, ...); the shares sum to alpha."""
    return alpha / (index * (index + 1))


# ------------------------------------------------------------------ judge calibration


def rogan_gladen(positive_rate: float, se: float, sp: float) -> float:
    """True prevalence behind an imperfect judge's positive rate, clipped to [0, 1]."""
    if se + sp <= 1:
        raise ValueError("judge is no better than chance (sensitivity + specificity <= 1)")
    return min(1.0, max(0.0, (positive_rate + sp - 1) / (se + sp - 1)))


def posterior_true(verdict: bool, se: float, sp: float, prevalence: float) -> float:
    """P(criterion truly met | this judge verdict), by Bayes' rule."""
    a = (se if verdict else 1 - se) * prevalence
    b = ((1 - sp) if verdict else sp) * (1 - prevalence)
    return a / (a + b) if a + b > 0 else prevalence


def active_mean(predictions: list[float], labels: list[float | None], propensities: list[float],
                alpha: float = 0.05) -> tuple[float, tuple[float, float]]:
    """Active statistical inference: mean label from a cheap prediction on every item plus labels on a
    sample drawn with known propensities (label None = not drawn). Large-sample normal interval."""
    from ..stats import _z
    if not predictions or not len(predictions) == len(labels) == len(propensities):
        raise ValueError("need equal-length, non-empty lists")
    if any(not 0 < p <= 1 for p in propensities):
        raise ValueError("propensities must be in (0, 1]")
    v = [f + ((y - f) / p if y is not None else 0.0) for f, y, p in zip(predictions, labels, propensities)]
    n, mean = len(v), sum(v) / len(v)
    se = math.sqrt(sum((x - mean) ** 2 for x in v) / max(n - 1, 1) / n)
    half = _z(1 - alpha / 2) * se
    return mean, (mean - half, mean + half)


def consensus(labels: dict[str, dict[str, bool]], min_items: int = 30) -> tuple[dict[str, float], str]:
    """P(true) per item from human labels, and the method used. Rater error rates cannot be identified
    from one or two raters, so Dawid-Skene runs only when enough items have three; otherwise vote share."""
    if sum(len(r) >= 3 for r in labels.values()) >= min_items:
        return dawid_skene(labels)[0], "dawid-skene"
    return {i: sum(r.values()) / len(r) for i, r in labels.items() if r}, "vote-share"


def dawid_skene(labels: dict[str, dict[str, bool]], iters: int = 100) -> tuple[dict[str, float], dict[str, tuple]]:
    """Consensus over human raters. labels: item -> rater -> bool.
    Returns P(true) per item and (sensitivity, specificity) per rater. For humans only: LLM judges
    share failure modes, which breaks the independence this model assumes."""
    post = {i: sum(r.values()) / len(r) for i, r in labels.items() if r}
    if not post:
        return {}, {}
    raters = sorted({r for v in labels.values() for r in v})
    acc: dict[str, tuple] = {}
    for _ in range(iters):
        prior = (sum(post.values()) + 1) / (len(post) + 2)
        for r in raters:
            seen = [(post[i], v[r]) for i, v in labels.items() if r in v]
            # Beta(4, 1) prior: raters are assumed mostly right until the data says otherwise.
            se = (sum(p for p, y in seen if y) + 4) / (sum(p for p, _ in seen) + 5)
            sp = (sum(1 - p for p, y in seen if not y) + 4) / (sum(1 - p for p, _ in seen) + 5)
            acc[r] = (se, sp)
        new = {}
        for i in post:
            lt, lf = math.log(prior), math.log(1 - prior)
            for r, y in labels[i].items():
                se, sp = acc[r]
                lt += math.log(se if y else 1 - se)
                lf += math.log(1 - sp if y else sp)
            new[i] = 1 / (1 + math.exp(min(700.0, lf - lt)))
        done = max(abs(new[i] - post[i]) for i in post) < 1e-6
        post = new
        if done:
            break
    return post, acc
