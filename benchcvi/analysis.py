from typing import Any

def _common_metrics() -> dict[str, Any]:
    """
    Create independent accumulators shared by global, dataset and CVI stats."""
    return {
        "acc": 0.0,
        "weighted_acc": 0.0,
        "mean_selected_quality": 0.0,
        "mean_best_quality": 0.0,
        "mean_ref_quality": 0.0
    }

def _common_accumulators() -> dict[str, Any]:
    """
    Create independent accumulators shared by global, dataset and CVI stats."""
    return {
        "exp_fnames": [],
        "n_exp": 0,
    }