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

    Maintains an unclipped signed dual threshold w_t in R updated strictly from the binary
    escalation indicator c_t in {0, 1} (zero ground-truth labels):
      - Gray-Zone Escalation (|s1_norm - c1| < w_t):  c_t = 1, invoke Stage-2 flagship detector
      - Fast-Real            (not escalated, s1_norm <= tau1_n): c_t = 0, authentic exit
      - Fast-Fake            (not escalated, s1_norm >  tau1_n): c_t = 0, synthetic fast-intercept
      - Signed dual update:  w_{t+1} = w_t + eta * (B - c_t)

    Whenever w_t <= 0 (budget-debt cooldown), |s1_norm - c1| >= 0 >= w_t guarantees c_t = 0
    even if s1_norm == c1 exactly, ensuring w_t >= min(w_0, -eta*(1-B)) for all t >= 1 and
    hence the UNCONDITIONAL deterministic upper bound:
        (1/T) sum_{t=1}^T c_t <= B + (w_0 + eta * (1 - B)) / (eta * T)
    for ANY adversarial stream (x_1, ..., x_T), plus exact two-sided O(1/T) convergence when
    |s1_norm - c1| <= R.
    """

    def __init__(
        self,
        target_budget: float = 0.20,
        eta: float = 0.25,
        alpha: float = 0.05,
        audit_prob: float = 0.0,
        audit_seed: int | None = None,
    ):
        self.B = float(target_budget)
        self.eta = float(eta)
        self.alpha = float(alpha)
        self.audit_prob = float(audit_prob)
        if not (0.0 <= self.audit_prob < self.B):
            raise ValueError(f"audit_prob must satisfy 0 <= audit_prob < target_budget ({self.B}), got {self.audit_prob}")
        # Budget-preserving gray-zone target: B_gray + (1 - B_gray) * audit_prob == B
        self.B_gray: float = (self.B - self.audit_prob) / (1.0 - self.audit_prob) if self.audit_prob > 0.0 else self.B
        self._audit_seed = audit_seed
        self._rng = np.random.default_rng(audit_seed)
        self.last_was_audit: bool = False

        self.m1: float = 0.0
        self.sd1: float = 1.0
        self.m2: float = 0.0
        self.sd2: float = 1.0
        self.c1: float = 0.0
        self.w0: float = 0.0
        self.w_t: float = 0.0
        self.tau1_n: float = 0.0
        self.tau2_n: float = 0.0
        self.threshold_mode: str = "strict_union_bound"

    def calibrate_fold_b(
        self,
        s1_fb: np.ndarray,
        s2_fb: np.ndarray,
        tags1: np.ndarray,
        tags2: np.ndarray | None = None,
        paired: bool = True,
        strict_union_bound: bool = False,
        threshold_mode: str | None = None,
        alpha1_frac: float = 0.5,
    ) -> "OnlineBudgetCascade":
        """
        Calibrate standardization, gray-zone center c1, initial half-width w0, and conformal thresholds.

        Thresholding modes (selectable via ``threshold_mode`` or legacy ``strict_union_bound``/``paired``):
          - ``"strict_union_bound"``: independent Stage-1/Stage-2 thresholds at
            ``(alpha1_frac * alpha, (1 - alpha1_frac) * alpha)`` guaranteeing routing-agnostic
            ``P(FP_t) <= alpha1 + alpha2 = alpha`` for ANY adaptive/adversarial ``w_t`` via union bound.
            Supports symmetric Bonferroni (``alpha1_frac=0.5``), recommended balanced asymmetric
            (``alpha1_frac=0.4`` -> ``(0.02, 0.03)``), and Stage-2-priority (``alpha1_frac=0.2`` -> ``(0.01, 0.04)``).
          - ``"separate_alpha"``: independent Stage-1/Stage-2 thresholds at alpha (routing-agnostic
            union bound <= 2*alpha; modular for heterogeneous black-box hosts).
          - ``"joint_empirical"``: shared paired Fold-B threshold tau_j at alpha (empirical heuristic;
            does not carry a routing-agnostic <= alpha guarantee under adaptive w_t).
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
        self.w0 = float(np.quantile(np.abs(s1n - self.c1), self.B_gray))
        self.w_t = self.w0

        if threshold_mode is None:
            if strict_union_bound:
                threshold_mode = "strict_union_bound"
            elif paired:
                threshold_mode = "joint_empirical"
            else:
                threshold_mode = "separate_alpha"
        self.threshold_mode = threshold_mode

        if threshold_mode == "strict_union_bound":
            f1 = float(alpha1_frac)
            if not (0.0 < f1 < 1.0):
                raise ValueError(f"alpha1_frac must lie in (0, 1), got {f1}")
            self.tau1_n = std_group_conformal_quantile(s1n, tags1, f1 * self.alpha)
            self.tau2_n = std_group_conformal_quantile(s2n, tags2, (1.0 - f1) * self.alpha)
        elif threshold_mode == "separate_alpha":
            self.tau1_n = self.c1
            self.tau2_n = std_group_conformal_quantile(s2n, tags2, self.alpha)
        elif threshold_mode == "joint_empirical":
            sc_joint = np.where(np.abs(s1n - self.c1) < self.w0, s2n, s1n)
            tau_j = std_group_conformal_quantile(sc_joint, tags2, self.alpha)
            self.tau1_n = tau_j
            self.tau2_n = tau_j
        else:
            raise ValueError(f"Unknown threshold_mode: {threshold_mode}")
        return self

    def reset_stream(self) -> None:
        self.w_t = self.w0
        self._rng = np.random.default_rng(self._audit_seed)
        self.last_was_audit = False

    def unconditional_upper_bound(self, horizon: int) -> float:
        """Exact deterministic Theorem 2 upper bound on gray-zone call rate (and total rate when audit_prob=0)."""
        w_min = min(self.w0, -self.eta * (1.0 - self.B_gray))
        return float(self.B_gray + (self.w0 - w_min) / (self.eta * max(1, int(horizon))))

    def expected_total_upper_bound(self, horizon: int) -> float:
        """Exact expected total call-rate upper bound under budget-preserving randomized audit."""
        g_ub = self.unconditional_upper_bound(horizon)
        return float(g_ub * (1.0 - self.audit_prob) + self.audit_prob)

    def step(self, s1_raw: float, stage2_fn: Callable[[], float]) -> tuple[bool, bool, str]:
        """
        Process one streaming image with the unclipped signed dual controller (plus optional
        budget-preserving randomized audit escalation when audit_prob > 0).
        Returns: (is_fake, called_stage2, route_label in {'fast_real', 'fast_fake', 'escalated'}).
        """
        s1n = (float(s1_raw) - self.m1) / self.sd1
        gray_call = abs(s1n - self.c1) < self.w_t
        audit_call = (not gray_call) and (self.audit_prob > 0.0) and (float(self._rng.random()) < self.audit_prob)
        call = gray_call or audit_call
        self.last_was_audit = audit_call
        if call:
            s2n = (float(stage2_fn()) - self.m2) / self.sd2
            is_fake = bool(s2n > self.tau2_n)
            route = "escalated"
        else:
            is_fake = bool(s1n > self.tau1_n)
            route = "fast_fake" if is_fake else "fast_real"
        self.w_t = self.w_t + self.eta * (self.B_gray - (1.0 if gray_call else 0.0))
        return is_fake, call, route
