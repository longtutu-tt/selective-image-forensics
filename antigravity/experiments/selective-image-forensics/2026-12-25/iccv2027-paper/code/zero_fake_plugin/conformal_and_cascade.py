"""
Exact Standard k-th Group-Conditional Split Conformal Control (Theorem 1)
and Label-Free Three-Way Online Budget-Locked Escalation Cascade (Theorem 2).
"""

from __future__ import annotations

import math
from typing import Callable

import numpy as np


def std_conformal_quantile(scores: np.ndarray, alpha: float = 0.05) -> float:
    """Exact standard split-conformal k-th order statistic: k = ceil((n+1)*(1-alpha)), +inf if k > n."""
    s = np.sort(np.asarray(scores, dtype=np.float64))
    n = len(s)
    k = int(math.ceil((n + 1) * (1.0 - alpha)))
    if k > n or n == 0:
        return float("inf")
    return float(s[max(0, k - 1)])


def std_group_conformal_quantile(scores: np.ndarray, groups: np.ndarray, alpha: float = 0.05) -> float:
    """Worst-source group-conditional split conformal threshold (Eq. 4)."""
    scores = np.asarray(scores, dtype=np.float64)
    groups = np.asarray(groups)
    qs = [std_conformal_quantile(scores[groups == g], alpha) for g in sorted(set(groups.tolist()))]
    return float(max(qs))


def exact_subset_avg_conformal(
    real_scores: np.ndarray,
    fake_scores: np.ndarray,
    n_cal: int = 40,
    alpha: float = 0.05,
) -> tuple[float, float]:
    """Exact combinatorial average of standard split-conformal (FPR, TPR) over all C(n_r, n_cal) splits."""
    sr = np.sort(np.asarray(real_scores, dtype=np.float64))
    sf = np.asarray(fake_scores, dtype=np.float64)
    n_r = len(sr)
    n_te = n_r - n_cal
    k = int(math.ceil((n_cal + 1) * (1.0 - alpha)))
    if k > n_cal or n_te <= 0:
        return 0.0, 0.0
    tot = math.comb(n_r, n_cal)
    ef, et = 0.0, 0.0
    for r in range(k - 1, n_r - (n_cal - k)):
        w = (math.comb(r, k - 1) * math.comb(n_r - 1 - r, n_cal - k)) / tot
        tau = sr[r]
        n_gt = int(np.sum(sr > tau))
        up = n_r - 1 - r
        exp_gt = (n_gt * (up - (n_cal - k)) / up) if (up > 0 and n_gt > 0) else 0.0
        ef += w * (exp_gt / n_te)
        et += w * float(np.mean(sf > tau))
    return float(ef), float(et)


class OnlineBudgetCascade:
    """
    Label-Free Three-Way Online Budget-Locked Escalation Cascade (Mode B).

    Routes each incoming image into:
      - Fast-Real  (s1_norm < c1 - w_t): immediate authentic exit (no Stage-2 call)
      - Fast-Fake  (s1_norm > c1 + w_t): immediate synthetic intercept (no Stage-2 call)
      - Gray-Zone  (|s1_norm - c1| <= w_t): escalate to Stage-2 flagship detector
    and updates w_{t+1} = max(0, w_t + eta * (B - c_t)) without any ground-truth labels.
    """

    def __init__(self, target_budget: float = 0.20, eta: float = 0.25, alpha: float = 0.05):
        self.B = float(target_budget)
        self.eta = float(eta)
        self.alpha = float(alpha)

        self.m1: float = 0.0
        self.sd1: float = 1.0
        self.m2: float = 0.0
        self.sd2: float = 1.0
        self.c1: float = 0.0
        self.w0: float = 0.0
        self.w_t: float = 0.0
        self.tau1_n: float = 0.0
        self.tau2_n: float = 0.0

    def calibrate_fold_b(
        self,
        s1_fb: np.ndarray,
        s2_fb: np.ndarray,
        tags1: np.ndarray,
        tags2: np.ndarray | None = None,
        paired: bool = True,
        strict_union_bound: bool = False,
    ) -> "OnlineBudgetCascade":
        """
        Calibrate standardization, gray-zone center c1, initial half-width w0, and conformal thresholds.

        If ``strict_union_bound=True``, sets independent Stage-1/Stage-2 thresholds at alpha/2 so that
        the routing-agnostic union bound P(FP_t) <= alpha/2 + alpha/2 = alpha holds unconditionally for
        ANY adaptive online sequence w_t without requiring stream exchangeability.
        """
        s1_fb = np.asarray(s1_fb, dtype=np.float64)
        s2_fb = np.asarray(s2_fb, dtype=np.float64)
        tags1 = np.asarray(tags1)
        tags2 = tags1 if tags2 is None else np.asarray(tags2)

        self.m1, self.sd1 = float(s1_fb.mean()), max(float(s1_fb.std()), 1e-6)
        self.m2, self.sd2 = float(s2_fb.mean()), max(float(s2_fb.std()), 1e-6)
        s1n = (s1_fb - self.m1) / self.sd1
        s2n = (s2_fb - self.m2) / self.sd2

        self.c1 = std_group_conformal_quantile(s1n, tags1, self.alpha)
        self.w0 = float(np.quantile(np.abs(s1n - self.c1), self.B))
        self.w_t = self.w0

        if strict_union_bound:
            self.tau1_n = std_group_conformal_quantile(s1n, tags1, 0.5 * self.alpha)
            self.tau2_n = std_group_conformal_quantile(s2n, tags2, 0.5 * self.alpha)
        elif paired:
            sc_joint = np.where(np.abs(s1n - self.c1) <= self.w0, s2n, s1n)
            tau_j = std_group_conformal_quantile(sc_joint, tags2, self.alpha)
            self.tau1_n = tau_j
            self.tau2_n = tau_j
        else:
            # Modular unpaired rule for heterogeneous black-box hosts (e.g., B-Free / DDA / DRCT)
            self.tau1_n = self.c1
            self.tau2_n = std_group_conformal_quantile(s2n, tags2, self.alpha)
        return self

    def reset_stream(self) -> None:
        self.w_t = self.w0

    def step(self, s1_raw: float, stage2_fn: Callable[[], float]) -> tuple[bool, bool, str]:
        """
        Process one streaming image.
        Returns: (is_fake, called_stage2, route_label in {'fast_real', 'fast_fake', 'escalated'}).
        """
        s1n = (float(s1_raw) - self.m1) / self.sd1
        call = abs(s1n - self.c1) <= self.w_t
        if call:
            s2n = (float(stage2_fn()) - self.m2) / self.sd2
            is_fake = bool(s2n > self.tau2_n)
            route = "escalated"
        else:
            is_fake = bool(s1n > self.tau1_n)
            route = "fast_fake" if is_fake else "fast_real"
        self.w_t = max(0.0, self.w_t + self.eta * (self.B - (1.0 if call else 0.0)))
        return is_fake, call, route
