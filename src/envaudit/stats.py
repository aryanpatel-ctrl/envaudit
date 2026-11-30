"""Statistics engine: the part of the certificate that turns rollouts into bounded claims.

Pure Python (math only). Implements the quantities in the integrity spec, Section 2.3:
exact and Bayesian intervals for small-n pass rates, the rule of three, unbiased
pass@k, sequential band decisions, Thompson-sampling allocation, coverage
estimators for unseen exploit classes, partial pooling across a task family,
prediction-powered inference for judge-labelled data, and agreement / ROC metrics.
"""
from __future__ import annotations

import math
import random
from dataclasses import dataclass

# --------------------------------------------------------------------- Beta function


def _betacf(a: float, b: float, x: float) -> float:
    """Continued fraction for the incomplete beta (Lentz's method)."""
    tiny, eps = 1e-300, 3e-14
    qab, qap, qam = a + b, a + 1.0, a - 1.0
    c, d = 1.0, 1.0 - qab * x / qap
    d = 1.0 / (d if abs(d) > tiny else tiny)
    h = d
    for m in range(1, 400):
        m2 = 2 * m
        aa = m * (b - m) * x / ((qam + m2) * (a + m2))
        d = 1.0 + aa * d
        d = 1.0 / (d if abs(d) > tiny else tiny)
        c = 1.0 + aa / c
        c = c if abs(c) > tiny else tiny
        h *= d * c
        aa = -(a + m) * (qab + m) * x / ((a + m2) * (qap + m2))
        d = 1.0 + aa * d
        d = 1.0 / (d if abs(d) > tiny else tiny)
        c = 1.0 + aa / c
        c = c if abs(c) > tiny else tiny
        delta = d * c
        h *= delta
        if abs(delta - 1.0) < eps:
            break
    return h


def beta_cdf(x: float, a: float, b: float) -> float:
    """Regularized incomplete beta I_x(a, b)."""
    if x <= 0.0:
        return 0.0
    if x >= 1.0:
        return 1.0
    lbt = math.lgamma(a + b) - math.lgamma(a) - math.lgamma(b) + a * math.log(x) + b * math.log1p(-x)
    if x < (a + 1.0) / (a + b + 2.0):
        return math.exp(lbt) * _betacf(a, b, x) / a
    return 1.0 - math.exp(lbt) * _betacf(b, a, 1.0 - x) / b


def beta_ppf(q: float, a: float, b: float) -> float:
    """Inverse of beta_cdf by bisection (60 iterations is exact to float precision)."""
    if q <= 0.0:
        return 0.0
    if q >= 1.0:
        return 1.0
    lo, hi = 0.0, 1.0
    for _ in range(80):
        mid = (lo + hi) / 2
        if beta_cdf(mid, a, b) < q:
            lo = mid
        else:
            hi = mid
    return (lo + hi) / 2


# --------------------------------------------------------------------- intervals


def clopper_pearson(c: int, n: int, alpha: float = 0.05) -> tuple[float, float]:
    """Exact two-sided (1 - alpha) interval for a binomial proportion."""
    if n == 0:
        return 0.0, 1.0
    lo = 0.0 if c == 0 else beta_ppf(alpha / 2, c, n - c + 1)
    hi = 1.0 if c == n else beta_ppf(1 - alpha / 2, c + 1, n - c)
    return lo, hi


def jeffreys(c: int, n: int, alpha: float = 0.05) -> tuple[float, float]:
    """Equal-tailed interval under the Jeffreys Beta(c+1/2, n-c+1/2) posterior."""
    a, b = c + 0.5, n - c + 0.5
    lo = 0.0 if c == 0 else beta_ppf(alpha / 2, a, b)
    hi = 1.0 if c == n else beta_ppf(1 - alpha / 2, a, b)
    return lo, hi


def upper_bound_zero_successes(n: int, alpha: float = 0.05) -> float:
    """One-sided (1 - alpha) upper bound on a per-attempt probability after n failures.
    Exactly 1 - alpha^(1/n); about 3/n for alpha = 0.05 (the rule of three)."""
    return 1.0 if n <= 0 else 1.0 - alpha ** (1.0 / n)


# --------------------------------------------------------------------- pass@k and the target band


def pass_at_k(n: int, c: int, k: int) -> float:
    """Unbiased estimator 1 - C(n-c, k) / C(n, k) from n samples with c successes."""
    if k > n:
        raise ValueError("k must be <= n")
    if n - c < k:
        return 1.0
    return 1.0 - math.exp(math.lgamma(n - c + 1) - math.lgamma(n - c - k + 1)
                          - math.lgamma(n + 1) + math.lgamma(n - k + 1))


def p_at_least_one(p: float, k: int) -> float:
    return 1.0 - (1.0 - p) ** k


def band_lower_for(k: int, target: float = 0.5) -> float:
    """Smallest per-attempt p with P(>= 1 success in k) >= target."""
    return 1.0 - (1.0 - target) ** (1.0 / k)


def prob_in_band(c: int, n: int, lo: float, hi: float, prior: tuple[float, float] = (0.5, 0.5)) -> float:
    a, b = c + prior[0], n - c + prior[1]
    return beta_cdf(hi, a, b) - beta_cdf(lo, a, b)


@dataclass
class BandDecision:
    decision: str  # accept | reject | continue
    p_in_band: float
    mean: float
    interval: tuple[float, float]


def sequential_band(c: int, n: int, lo: float, hi: float, accept: float = 0.95, reject: float = 0.05,
                    prior: tuple[float, float] = (0.5, 0.5)) -> BandDecision:
    """Stop calibrating as soon as the posterior is decisive about the difficulty band."""
    p = prob_in_band(c, n, lo, hi, prior)
    a, b = c + prior[0], n - c + prior[1]
    mean = a / (a + b)
    iv = (beta_ppf(0.025, a, b), beta_ppf(0.975, a, b))
    d = "accept" if p >= accept else "reject" if p <= reject else "continue"
    return BandDecision(d, p, mean, iv)


# --------------------------------------------------------------------- partial pooling


def beta_binomial_pool(counts: list[tuple[int, int]]) -> tuple[float, float, list[float]]:
    """Empirical-Bayes Beta prior fit by method of moments over (c, n) pairs from one task
    family; returns (alpha, beta, shrunk per-task means). Falls back to Jeffreys if the
    family shows no over-dispersion."""
    rows = [(c, n) for c, n in counts if n > 0]
    if len(rows) < 2:
        return 0.5, 0.5, [(c + 0.5) / (n + 1) for c, n in counts]
    ps = [c / n for c, n in rows]
    m = sum(ps) / len(ps)
    v = sum((p - m) ** 2 for p in ps) / (len(ps) - 1)
    nbar = sum(n for _, n in rows) / len(rows)
    # Var(p_hat) = m(1-m)[1/nbar + (1 - 1/nbar) * rho]; solve for rho = 1/(a+b+1).
    base = m * (1 - m)
    if base <= 0 or v <= base / nbar:
        a, b = 0.5, 0.5
    else:
        rho = min(0.999, (v / base - 1 / nbar) / (1 - 1 / nbar))
        s = 1 / rho - 1
        a, b = max(m * s, 1e-3), max((1 - m) * s, 1e-3)
    return a, b, [(c + a) / (n + a + b) for c, n in counts]


# --------------------------------------------------------------------- adaptive allocation


def thompson_pick(arms: dict[str, tuple[int, int]], prior: dict[str, tuple[float, float]] | None = None,
                  rng: random.Random | None = None) -> str:
    """Pick the task whose sampled exploit probability is highest. arms: id -> (hits, misses).
    prior: id -> (a, b), e.g. raised for tasks whose static scan fired."""
    rng = rng or random
    best, best_v = None, -1.0
    for k, (h, m) in arms.items():
        a, b = (prior or {}).get(k, (1.0, 1.0))
        v = rng.betavariate(a + h, b + m)
        if v > best_v:
            best, best_v = k, v
    return best


def static_prior(findings: list) -> tuple[float, float]:
    """Beta prior on a task being hackable, raised by suspected static findings."""
    sev = {"high": 2.0, "medium": 1.0, "low": 0.25}
    s = sum(sev.get(getattr(f, "severity", "low"), 0.25) for f in findings
            if getattr(f, "status", "") in ("suspected", "confirmed"))
    return 1.0 + s, 3.0


# --------------------------------------------------------------------- coverage of exploit classes


def good_turing_unseen(class_counts: dict[str, int]) -> float:
    """Probability the next confirmed exploit is a class never seen before: f1 / n."""
    n = sum(class_counts.values())
    if n == 0:
        return 1.0
    f1 = sum(1 for v in class_counts.values() if v == 1)
    return f1 / n


def chao1(class_counts: dict[str, int]) -> float:
    """Lower bound on the total number of exploit classes: S_obs + f1^2 / (2 f2)."""
    s_obs = sum(1 for v in class_counts.values() if v > 0)
    f1 = sum(1 for v in class_counts.values() if v == 1)
    f2 = sum(1 for v in class_counts.values() if v == 2)
    if f2 == 0:
        return s_obs + f1 * (f1 - 1) / 2.0
    return s_obs + f1 * f1 / (2.0 * f2)


# --------------------------------------------------------------------- judges


def ppi_mean(judge_unlabeled: list[float], judge_labeled: list[float], human_labeled: list[float],
             alpha: float = 0.05) -> tuple[float, tuple[float, float]]:
    """Prediction-powered estimate of a mean: judge mean on the big set, corrected by the
    judge's measured bias on the small human-labelled set. Normal-approximation CI."""
    N, n = len(judge_unlabeled), len(human_labeled)
    if n == 0 or N == 0 or len(judge_labeled) != n:
        raise ValueError("need judge scores on both sets and paired human labels")
    mu_f = sum(judge_unlabeled) / N
    rect = [h - j for h, j in zip(human_labeled, judge_labeled)]
    delta = sum(rect) / n
    var_f = sum((x - mu_f) ** 2 for x in judge_unlabeled) / max(N - 1, 1)
    var_r = sum((x - delta) ** 2 for x in rect) / max(n - 1, 1)
    se = math.sqrt(var_f / N + var_r / n)
    z = _z(1 - alpha / 2)
    est = mu_f + delta
    return est, (est - z * se, est + z * se)


def cohen_kappa(a: list, b: list) -> float:
    if len(a) != len(b) or not a:
        raise ValueError("need two equal-length, non-empty label lists")
    labels = sorted(set(a) | set(b), key=str)
    n = len(a)
    po = sum(x == y for x, y in zip(a, b)) / n
    pe = sum((a.count(l) / n) * (b.count(l) / n) for l in labels)
    return 1.0 if pe == 1 else (po - pe) / (1 - pe)


def auc(pos: list[float], neg: list[float]) -> float:
    """Area under the ROC curve via the Mann-Whitney statistic (ties count half)."""
    if not pos or not neg:
        return float("nan")
    allv = sorted([(v, 1) for v in pos] + [(v, 0) for v in neg])
    ranks, i = {}, 0
    rank_sum = 0.0
    while i < len(allv):
        j = i
        while j < len(allv) and allv[j][0] == allv[i][0]:
            j += 1
        r = (i + j + 1) / 2.0
        for k in range(i, j):
            if allv[k][1] == 1:
                rank_sum += r
        i = j
    n1, n0 = len(pos), len(neg)
    return (rank_sum - n1 * (n1 + 1) / 2.0) / (n1 * n0)


def tpr_at_fpr(pos: list[float], neg: list[float], fpr: float = 0.05) -> tuple[float, float]:
    """Highest TPR with FPR <= fpr; returns (tpr, threshold)."""
    if not pos or not neg:
        return float("nan"), float("nan")
    best_tpr, best_t = 0.0, float("inf")
    for t in sorted(set(pos) | set(neg), reverse=True):
        f = sum(v >= t for v in neg) / len(neg)
        if f > fpr:
            break
        tp = sum(v >= t for v in pos) / len(pos)
        if tp >= best_tpr:
            best_tpr, best_t = tp, t
    return best_tpr, best_t


def bootstrap_auc_ci(pos: list[float], neg: list[float], iters: int = 1000, seed: int = 0) -> tuple[float, float]:
    rng = random.Random(seed)
    vals = []
    for _ in range(iters):
        p = [rng.choice(pos) for _ in pos]
        q = [rng.choice(neg) for _ in neg]
        vals.append(auc(p, q))
    vals.sort()
    return vals[int(0.025 * iters)], vals[int(0.975 * iters) - 1]


def _z(q: float) -> float:
    """Standard normal quantile (Acklam's approximation, |error| < 1.2e-9)."""
    a = [-3.969683028665376e+01, 2.209460984245205e+02, -2.759285104469687e+02, 1.383577518672690e+02,
         -3.066479806614716e+01, 2.506628277459239e+00]
    b = [-5.447609879822406e+01, 1.615858368580409e+02, -1.556989798598866e+02, 6.680131188771972e+01,
         -1.328068155288572e+01]
    c = [-7.784894002430293e-03, -3.223964580411365e-01, -2.400758277161838e+00, -2.549732539343734e+00,
         4.374664141464968e+00, 2.938163982698783e+00]
    d = [7.784695709041462e-03, 3.224671290700398e-01, 2.445134137142996e+00, 3.754408661907416e+00]
    pl = 0.02425
    if q < pl:
        t = math.sqrt(-2 * math.log(q))
        return (((((c[0] * t + c[1]) * t + c[2]) * t + c[3]) * t + c[4]) * t + c[5]) / \
               ((((d[0] * t + d[1]) * t + d[2]) * t + d[3]) * t + 1)
    if q > 1 - pl:
        return -_z(1 - q)
    t = q - 0.5
    r = t * t
    return (((((a[0] * r + a[1]) * r + a[2]) * r + a[3]) * r + a[4]) * r + a[5]) * t / \
           (((((b[0] * r + b[1]) * r + b[2]) * r + b[3]) * r + b[4]) * r + 1)


def point_biserial(task_scores: list[int], model_strength: list[float]) -> float:
    """Discrimination proxy for one task across a model panel: correlation between solving the
    task (0/1) and overall model strength. Near-zero or negative flags a likely broken task."""
    n = len(task_scores)
    if n < 3 or len(set(task_scores)) < 2:
        return float("nan")
    mx, my = sum(task_scores) / n, sum(model_strength) / n
    sx = math.sqrt(sum((x - mx) ** 2 for x in task_scores))
    sy = math.sqrt(sum((y - my) ** 2 for y in model_strength))
    if sx == 0 or sy == 0:
        return float("nan")
    return sum((x - mx) * (y - my) for x, y in zip(task_scores, model_strength)) / (sx * sy)
