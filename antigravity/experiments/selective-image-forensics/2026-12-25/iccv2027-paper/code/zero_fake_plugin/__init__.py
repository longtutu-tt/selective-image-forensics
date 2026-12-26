"""Zero-Fake Forensic Plugin (ICCV 2027 Anonymous Reference Package)."""

from .patch_pooling import (
    extract_5crops_pil,
    l2_normalize,
    patch_lse,
    patch_lse_scale_invariant,
    patch_top_k,
    two_view_lse,
)
from .postail_calibrator import PosTailCalibrator
from .conformal_and_cascade import (
    OnlineBudgetCascade,
    exact_subset_avg_conformal,
    std_conformal_quantile,
    std_group_conformal_quantile,
)

__all__ = [
    "extract_5crops_pil",
    "l2_normalize",
    "patch_lse",
    "patch_lse_scale_invariant",
    "patch_top_k",
    "two_view_lse",
    "PosTailCalibrator",
    "OnlineBudgetCascade",
    "exact_subset_avg_conformal",
    "std_conformal_quantile",
    "std_group_conformal_quantile",
]
