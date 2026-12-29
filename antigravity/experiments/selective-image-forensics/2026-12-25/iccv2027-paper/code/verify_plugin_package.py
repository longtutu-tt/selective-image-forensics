"""
Self-Contained Unit & Theorem Verification Suite for `zero_fake_plugin` (ICCV 2027 Anonymous Package).

Verifies:
  1. Proposition 1 (PatchLSE recovers sparse single-crop artifact signal vs mean pooling).
  2. Proposition 2 (Exact axis invariance b(z + gamma*w) = b(z) to <1e-10, clean preservation,
     and strictly Fold-A-only multi-view group-conformal drift gate).
  3. Theorem 1     (Exact standard k-th Split Conformal finite-sample FPR <= alpha + edge k>n -> +inf).
  4. Theorem 2A    (Distribution-free O(1/T) budget convergence under non-stationary burst pi_t).
  5. Theorem 2B    (Adversarial counterexample regression tests: constant s1==c1 and |s1-c1|==eps
     that broke clipped max(0, ...) controllers, verifying exact unconditional upper & two-sided bounds).
"""

from __future__ import annotations

import numpy as np

from zero_fake_plugin import (
    OnlineBudgetCascade,
    PosTailCalibrator,
    l2_normalize,
    patch_lse,
    std_conformal_quantile,
    std_group_conformal_quantile,
)


def test_prop1_sparse_patch_lse():
    rng = np.random.default_rng(42)
    n, m = 4000, 5
    real_crops = rng.normal(0.0, 0.02, size=(n, m))
    fake_crops = rng.normal(0.0, 0.02, size=(n, m))
    # Only 1 of 5 crops carries localized synthetic artifact (+0.07)
    idx = rng.integers(0, m, size=n)
    fake_crops[np.arange(n), idx] += 0.07

    r_mean, f_mean = real_crops.mean(axis=1), fake_crops.mean(axis=1)
    r_lse, f_lse = patch_lse(real_crops, beta=50.0), patch_lse(fake_crops, beta=50.0)
    tau_m = std_conformal_quantile(r_mean, 0.05)
    tau_l = std_conformal_quantile(r_lse, 0.05)
    tpr_m, tpr_l = float(np.mean(f_mean > tau_m)), float(np.mean(f_lse > tau_l))
    assert tpr_l > tpr_m + 0.15, f"Expected strong PatchLSE gain, got LSE={tpr_l:.3f} vs Mean={tpr_m:.3f}"
    print(f"[PASS] Prop. 1 Sparse PatchLSE: TPR@5% Mean={tpr_m*100:.1f}% -> PatchLSE={tpr_l*100:.1f}%")


def test_prop2_postail_invariance_and_clean_preservation():
    rng = np.random.default_rng(7)
    d, k_cond, n_proto, n_fa = 64, 10, 40, 200
    w = rng.normal(size=d)
    w /= np.linalg.norm(w)

    # Create orthogonal format shifts + positive upward score drift on compressed formats
    u_fmt = rng.normal(size=(k_cond, d))
    u_fmt -= np.outer(u_fmt @ w, w)
    u_fmt = l2_normalize(u_fmt) * 0.90
    true_drift = np.linspace(0.0, 0.14, k_cond)

    def make_base(m):
        b = rng.normal(size=(m, d))
        b -= np.outer(b @ w, w)
        return l2_normalize(b) + rng.normal(0.0, 0.015, size=(m, 1)) * w[None, :]

    base_proto = make_base(n_proto)
    z_grid = np.stack([l2_normalize(base_proto + u_fmt[k] + true_drift[k] * w) for k in range(k_cond)], axis=1)

    base_fa = make_base(n_fa)
    z_fa_clean = l2_normalize(base_fa + u_fmt[0])
    z_fa_views = [
        l2_normalize(base_fa + u_fmt[k] + true_drift[k] * w + rng.normal(0, 0.005, size=(n_fa, d)))
        for k in (3, 6, 9)
    ]
    pids = np.array([f"p_{i:04d}" for i in range(n_fa)])
    stags = np.array(["src_a"] * (n_fa // 2) + ["src_b"] * (n_fa - n_fa // 2))

    cal = PosTailCalibrator(q_clean=0.75, n_nuis_dims=9, alpha=0.05).fit_from_paired_authentic(
        z_grid=z_grid,
        ref_idx=0,
        w_dir=w,
        z_fa_clean=z_fa_clean,
        z_fa_views=z_fa_views,
        photo_ids=pids,
        source_tags=stags,
    )
    # 1. Exact axis invariance on PUBLIC estimate_drift() API: b(z + gamma * w) == b(z) to <1e-12
    z_test = l2_normalize(rng.normal(size=(100, d)))
    b0 = cal.estimate_drift(z_test)
    b1 = cal.estimate_drift(z_test + 0.5 * w[None, :])
    max_axis_err = float(np.max(np.abs(b1 - b0)))
    assert max_axis_err < 1e-12, f"Public API axis invariance violated: {max_axis_err}"

    # 2. Clean preservation: >= 75% of clean Fold-A photos receive ZERO modification
    s_raw = z_fa_clean @ cal.w_unit
    s_pt = cal.score(z_fa_clean, s_raw, respect_gate=False)
    frac_unchanged = float(np.mean(np.isclose(s_pt, s_raw, atol=1e-12)))
    assert frac_unchanged >= 0.74, f"Clean preservation failed: {frac_unchanged:.3f}"
    assert cal.gate_active and cal.val_r2 > 0.7 and cal.fa_comp2_fpr > 0.05, (
        f"Expected active Fold-A gate, got active={cal.gate_active}, R2={cal.val_r2:.3f}, c2_fpr={cal.fa_comp2_fpr:.3f}"
    )

    # 3. Verify gate disables automatically when host has zero upward drift (compression-robust host)
    z_fa_nodrift = [l2_normalize(base_fa + u_fmt[k] + rng.normal(0, 0.005, size=(n_fa, d))) for k in (3, 6, 9)]
    cal_off = PosTailCalibrator(q_clean=0.75, n_nuis_dims=9, alpha=0.05).fit_from_paired_authentic(
        z_grid=z_grid,
        ref_idx=0,
        w_dir=w,
        z_fa_clean=z_fa_clean,
        z_fa_views=z_fa_nodrift,
        photo_ids=pids,
        source_tags=stags,
    )
    assert not cal_off.gate_active, f"Expected OFF gate for zero-drift host, got c2_fpr={cal_off.fa_comp2_fpr:.3f}"

    # 4. Verify codec-diverse stress_view_indices catches codec-selective drift (e.g. JPEG=0, WebP>alpha)
    z_fa_selective = [
        l2_normalize(base_fa + u_fmt[3] + rng.normal(0, 0.005, size=(n_fa, d))),
        l2_normalize(base_fa + u_fmt[6] + rng.normal(0, 0.005, size=(n_fa, d))),
        l2_normalize(base_fa + u_fmt[8] + rng.normal(0, 0.005, size=(n_fa, d))),  # comp2: 0 drift
        l2_normalize(base_fa + u_fmt[9] + true_drift[9] * w + rng.normal(0, 0.005, size=(n_fa, d))),  # webp50: +drift
    ]
    cal_cd = PosTailCalibrator(q_clean=0.75, n_nuis_dims=9, alpha=0.05).fit_from_paired_authentic(
        z_grid=z_grid,
        ref_idx=0,
        w_dir=w,
        z_fa_clean=z_fa_clean,
        z_fa_views=z_fa_selective,
        photo_ids=pids,
        source_tags=stags,
        stress_view_indices=(2, 3),
    )
    assert cal_cd.gate_active and cal_cd.fa_stress_fprs[3] > 0.05, f"Expected codec-diverse ON, got {cal_cd.fa_stress_fprs}"
    print(
        f"[PASS] Prop. 2 PosTailCal: axis_err={max_axis_err:.2e}, clean_unchanged={frac_unchanged*100:.1f}%, "
        f"Val-R2={cal.val_r2:.3f}, FA_c2_FPR={cal.fa_comp2_fpr*100:.1f}% (ON), nodrift=OFF, codec_diverse_W50={cal_cd.fa_stress_fprs[3]*100:.1f}% (ON)"
    )


def test_thm1_exact_group_conformal():
    # Edge case: k > n -> +inf
    assert std_conformal_quantile(np.array([0.1, 0.2, 0.3]), alpha=0.05) == float("inf")
    rng = np.random.default_rng(123)
    fprs = []
    for _ in range(300):
        s_g1 = rng.normal(0.0, 1.0, size=100)
        s_g2 = rng.normal(0.4, 1.0, size=100)
        tau = std_group_conformal_quantile(
            np.concatenate([s_g1, s_g2]),
            np.array(["g1"] * 100 + ["g2"] * 100),
            alpha=0.05,
        )
        # Adversarial mixture: 100% from the harder group g2
        fprs.append(float(np.mean(rng.normal(0.4, 1.0, size=200) > tau)))
    mean_fpr = float(np.mean(fprs))
    assert mean_fpr <= 0.055, f"Group conformal FPR exceeded bound: {mean_fpr:.4f}"
    print(f"[PASS] Thm. 1 Exact Group-CP: edge k>n=+inf OK, empirical worst-group FPR={mean_fpr*100:.2f}% (target <=5%)")


def test_thm2_online_budget_burst():
    rng = np.random.default_rng(2026)
    s1_fb = rng.normal(0.0, 1.0, size=500)
    s2_fb = rng.normal(0.0, 1.0, size=500)
    tags = np.array(["coco"] * 250 + ["laion"] * 250)
    casc = OnlineBudgetCascade(target_budget=0.20, eta=0.25, alpha=0.05).calibrate_fold_b(s1_fb, s2_fb, tags, paired=True)

    # Non-stationary 4-phase fake-surge burst (5% -> 50% -> 30% -> 5%, T=2000)
    phases = [0.05, 0.50, 0.30, 0.05]
    calls, routes = [], []
    for pi in phases:
        for _ in range(500):
            is_f = rng.random() < pi
            s1 = rng.normal(2.2 if is_f else 0.0, 1.0)
            s2 = rng.normal(3.0 if is_f else 0.0, 1.0)
            _, called, rt = casc.step(s1, stage2_fn=lambda v=s2: v)
            calls.append(called)
            routes.append(rt)

    cr = float(np.mean(calls))
    upper_bound = casc.unconditional_upper_bound(len(calls))
    assert cr <= upper_bound + 1e-12, f"Unconditional Theorem 2 upper bound violated: {cr} > {upper_bound}"
    assert abs(cr - 0.20) < 0.015, f"Expected tight convergence near 20%, got {cr*100:.2f}%"
    n_ff = sum(r == "fast_fake" for r in routes)

    # Also verify strict routing-agnostic union-bound modes: symmetric (0.5), balanced Asym 2/3% (0.4), and 1/4% (0.2)
    for f1 in (0.5, 0.4, 0.2):
        casc_u = OnlineBudgetCascade(target_budget=0.20, eta=0.25, alpha=0.05).calibrate_fold_b(
            s1_fb, s2_fb, tags, paired=True, strict_union_bound=True, alpha1_frac=f1
        )
        fps = [casc_u.step(rng.normal(0.0, 1.0), stage2_fn=lambda: rng.normal(0.0, 1.0))[0] for _ in range(1000)]
        fpr_u = float(np.mean(fps))
        assert fpr_u <= 0.06, f"Strict union-bound (f1={f1}) FPR exceeded bound: {fpr_u:.4f}"
    print(f"[PASS] Thm. 2A OnlineB20 Burst: call_rate={cr*100:.2f}% (bound<={upper_bound*100:.2f}%), fast_fake={n_ff}/{len(routes)}, union_FPR(sym/2-3/1-4)={fpr_u*100:.2f}%")


def test_thm2_adversarial_counterexamples():
    """
    Regression test for adversarial boundary streams that break clipped max(0, ...) controllers:
      - Counterexample A: constant s1_norm == c1 (clipped controller -> 100% calls)
      - Counterexample B: constant |s1_norm - c1| == 1e-6 (clipped controller -> 50.1% calls)
      - Counterexample C: bounded alternating extreme stream (|s1_norm - c1| <= R = 5.0)
    Verifies exact deterministic Theorem 2 upper & two-sided O(1/T) bounds on ALL three.
    """
    rng = np.random.default_rng(2027)
    s1_fb = rng.normal(0.0, 1.0, size=500)
    s2_fb = rng.normal(0.0, 1.0, size=500)
    tags = np.array(["coco"] * 250 + ["laion"] * 250)
    T = 2000

    for label, delta_fn, R_bound in [
        ("exact_boundary_s1==c1", lambda t: 0.0, 0.0),
        ("near_boundary_eps=1e-6", lambda t: 1e-6, 1e-6),
        ("alternating_extremes_R=5", lambda t: 0.0 if (t % 7 < 3) else 5.0, 5.0),
    ]:
        casc = OnlineBudgetCascade(target_budget=0.20, eta=0.25, alpha=0.05).calibrate_fold_b(
            s1_fb, s2_fb, tags, threshold_mode="strict_union_bound"
        )
        calls = []
        w_min_obs, w_max_obs = casc.w_t, casc.w_t
        for t in range(T):
            s1_raw = casc.m1 + (casc.c1 + delta_fn(t)) * casc.sd1
            _, called, _ = casc.step(s1_raw, stage2_fn=lambda: 0.0)
            calls.append(called)
            w_min_obs = min(w_min_obs, casc.w_t)
            w_max_obs = max(w_max_obs, casc.w_t)

        cr = float(np.mean(calls))
        ub = casc.unconditional_upper_bound(T)
        w_max_th = max(casc.w0, R_bound + casc.eta * casc.B)
        lb = casc.B - max(0.0, w_max_th - casc.w0) / (casc.eta * T)
        w_min_th = min(casc.w0, -casc.eta * (1.0 - casc.B))

        assert w_min_obs >= w_min_th - 1e-12, f"{label}: w_t fell below w_min: {w_min_obs} < {w_min_th}"
        assert w_max_obs <= w_max_th + 1e-12, f"{label}: w_t exceeded w_max: {w_max_obs} > {w_max_th}"
        assert lb - 1e-12 <= cr <= ub + 1e-12, f"{label}: call_rate={cr:.6f} outside [{lb:.6f}, {ub:.6f}]"
        print(
            f"[PASS] Thm. 2B Adversarial ({label}): call_rate={cr*100:.2f}% in "
            f"[{lb*100:.2f}%, {ub*100:.2f}%], w_t in [{w_min_obs:.3f}, {w_max_obs:.3f}]"
        )


def test_thm2_randomized_cooldown_audit():
    """Verify budget-preserving randomized audit eliminates deterministic w_t <= 0 cooldown blind spots."""
    rng = np.random.default_rng(2028)
    s1_fb = rng.normal(0.0, 1.0, size=500)
    s2_fb = rng.normal(0.0, 1.0, size=500)
    tags = np.array(["coco"] * 250 + ["laion"] * 250)
    T = 2000

    # Baseline (audit_prob=0.0) has 0% detection when adversary injects Stage-1-evading fakes during w_t <= 0
    results = {}
    for pa in (0.0, 0.05):
        casc = OnlineBudgetCascade(target_budget=0.20, eta=0.25, alpha=0.05, audit_prob=pa, audit_seed=2028).calibrate_fold_b(
            s1_fb, s2_fb, tags, threshold_mode="strict_union_bound", alpha1_frac=0.4
        )
        tot_calls = cool_n = cool_hits = 0
        for _ in range(T):
            in_cool = casc.w_t <= 0.0
            s1_raw = casc.m1 + (casc.c1 - 2.0 if in_cool else casc.c1) * casc.sd1
            _, called, _ = casc.step(s1_raw, stage2_fn=lambda: casc.m2 + (casc.tau2_n + 2.0) * casc.sd2)
            tot_calls += int(called)
            if in_cool:
                cool_n += 1
                cool_hits += int(called)
        results[pa] = (tot_calls / T, cool_hits / max(1, cool_n), casc.expected_total_upper_bound(T))

    assert results[0.0][1] == 0.0, f"Expected deterministic cooldown blind spot at audit_prob=0, got {results[0.0][1]}"
    assert results[0.05][1] >= 0.03, f"Expected positive cooldown audit detection at audit_prob=0.05, got {results[0.05][1]}"
    assert results[0.05][0] <= 0.22, f"Randomized audit exceeded budget tolerance: {results[0.05][0]}"
    print(
        f"[PASS] Thm. 2C Cooldown Audit: p=0% cool_detect=0.0% -> p=5% cool_detect={results[0.05][1]*100:.2f}% "
        f"(total_call={results[0.05][0]*100:.2f}%, E[ub]={results[0.05][2]*100:.2f}%)"
    )


if __name__ == "__main__":
    test_prop1_sparse_patch_lse()
    test_prop2_postail_invariance_and_clean_preservation()
    test_thm1_exact_group_conformal()
    test_thm2_online_budget_burst()
    test_thm2_adversarial_counterexamples()
    test_thm2_randomized_cooldown_audit()
    print("ALL 6 PLUGIN & THEOREM VERIFICATION CHECKS (INCLUDING ADVERSARIAL & COOLDOWN AUDIT) PASSED!")
