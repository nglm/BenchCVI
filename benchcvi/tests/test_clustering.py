
import numpy as np
import pytest

from pycvi.cluster import get_clustering

from benchcvi.config import interpret_config
from benchcvi.clustering import (
    decompose_exp_fnames, f_quality, compute_VI_quality, group_exp_by_dataset, filter_experiments
)
from benchcvi.exp import create_clusterings

def test_f_quality():
    # Test that f_quality returns the expected values for known VI values
    quality = f_quality(0.0)
    assert np.isclose(quality, 1.0)
    assert isinstance(quality, float)

def test_compute_VI_quality():
    # Test that compute_VI_quality returns the expected values for known true and predicted clusterings
    true_clusters = get_clustering(np.array([0, 0, 1, 1]))
    clusterings = {
        2: get_clustering(np.array([0, 0, 1, 1])),
        3: get_clustering(np.array([0, 0, 1, 2])),
        4: get_clustering(np.array([0, 1, 2, 3]))
    }
    VIs, qualities = compute_VI_quality(true_clusters, clusterings)
    assert isinstance(VIs, dict)
    assert isinstance(qualities, dict)
    assert all(isinstance(v, float) for v in VIs.values())
    assert all(isinstance(q, float) for q in qualities.values())

def test_decompose_exp_fnames():

    exp_fnames = [
        "res/KMeans/artificial/2d-4c-no-clustering.json",
        "res/Agglomerative-Single/artificial/2d-4c-no-clustering.json",
        "res/Agglomerative-Ward/artificial/2d-4c-no-clustering.json",
        "res/KMeans/artificial/2d-4c-no-CVI.json",
        "res/Agglomerative-Single/artificial/2d-4c-no-CVI.json",
        "res/Agglomerative-Ward/artificial/2d-4c-no-CVI.json"
    ]

    expected_output = [
        ("KMeans", "artificial/2d-4c-no"),
        ("Agglomerative-Single", "artificial/2d-4c-no"),
        ("Agglomerative-Ward", "artificial/2d-4c-no"),
        ("KMeans", "artificial/2d-4c-no"),
        ("Agglomerative-Single", "artificial/2d-4c-no"),
        ("Agglomerative-Ward", "artificial/2d-4c-no")
    ]
    output = decompose_exp_fnames(exp_fnames)
    assert output == expected_output

def test_group_exp_by_dataset(
    config_data, config_clustering, config_data_ts, config_clustering_ts,
    path_test,
):

    # ----------------- static data --------------------
    config = {
        **config_data,
        **config_clustering
    }
    config["config_data"]["path_res"] = f"{path_test}test_group_exp_by_dataset/"

    config = interpret_config(config)
    log = create_clusterings(config, re_run=True)

    exp = log["log_clustering"]["path_exp"]
    datasets = log["log_data"]["kept_datasets"]

    grouped_exp = group_exp_by_dataset(exp)

    # Is dict
    assert isinstance(grouped_exp, dict)
    # Each dataset is represented
    assert all(d in grouped_exp for d in datasets)
    assert len(grouped_exp) == len(datasets)
    # Each experiment is represented
    assert all(any(exp in grouped_exp[d] for d in datasets) for exp in exp)

    # ----------------- time-series data --------------------
    config = {
        **config_data_ts,
        **config_clustering_ts
    }
    config["config_data"]["path_res"] = f"{path_test}test_group_exp_by_dataset/"

    config = interpret_config(config)
    log = create_clusterings(config, re_run=True)

    exp = log["log_clustering"]["path_exp"]
    datasets = log["log_data"]["kept_datasets"]

    grouped_exp = group_exp_by_dataset(exp)

    # Is dict
    assert isinstance(grouped_exp, dict)
    # Each dataset is represented
    assert all(d in grouped_exp for d in datasets)
    assert len(grouped_exp) == len(datasets)
    # Each experiment is represented
    assert all(any(exp in grouped_exp[d] for d in datasets) for exp in exp)


def test_filter_experiments(
    config_data_ts, config_clustering_ts,
    config_data, config_clustering_mixed, config_clustering_indpt_k, path_test
):


    # ====================== K-BASED, TS ==============================
    config = {
        **config_data_ts,
        **config_clustering_ts
    }
    config["config_data"]["path_res"] = f"{path_test}test_filter_experiments/"

    config = interpret_config(config)
    log = create_clusterings(config, re_run=True)

    exp = log["log_clustering"]["path_exp"]
    datasets = log["log_data"]["kept_datasets"]

    # -------------- With no constraints ------------------
    filtered_exp, filtered_datasets = filter_experiments(exp)

    # Check types
    assert isinstance(filtered_exp, dict)
    assert isinstance(filtered_datasets, dict)
    assert isinstance(filtered_exp["kept_experiments"], list)
    assert isinstance(filtered_exp["dropped_experiments"], dict)
    assert all(isinstance(v, list) for v in filtered_datasets.values())

    # Check that best q_ref and q_best are present
    assert len(filtered_exp["best_q_ref"]) == len(datasets)
    assert len(filtered_exp["best_q_best"]) == len(datasets)

    # Check that everything is kept when no constraints are given
    assert len(filtered_exp["kept_experiments"]) == len(exp)
    assert set(filtered_exp["kept_experiments"]) == set(exp)
    assert len(filtered_datasets["kept_datasets"]) == len(datasets)
    assert set(filtered_datasets["kept_datasets"]) == set(datasets)

    # Check that dropped lists are empty when no constraints are given
    assert all(v == [] for v in filtered_exp["dropped_experiments"].values())
    assert len(filtered_datasets["dropped_datasets"]) == 0

    # -------------- With constraints ---------------------
    filtered_exp, filtered_datasets = filter_experiments(
        exp, best_q_ref_only=True
    )

    # Check types
    assert isinstance(filtered_exp, dict)
    assert isinstance(filtered_datasets, dict)
    assert isinstance(filtered_exp["kept_experiments"], list)
    assert isinstance(filtered_exp["dropped_experiments"], dict)
    assert all(isinstance(v, list) for v in filtered_datasets.values())

    # Check that best q_ref and q_best are present
    assert len(filtered_exp["best_q_ref"]) == len(datasets)
    assert len(filtered_exp["best_q_best"]) == len(datasets)

    # Check that all datasets are kept
    assert len(filtered_datasets["dropped_datasets"]) == 0
    assert len(filtered_datasets["kept_datasets"]) == len(datasets)
    assert set(filtered_datasets["kept_datasets"]) == set(datasets)

    # Assert that there are as many kept experiments as there are datasets
    # since we are keeping only the best experiment for each dataset
    assert len(filtered_exp["kept_experiments"]) == len(datasets)

    # ============ MIXED NOT K-BASED / NOT K-BASED ==================
    config = {
        **config_data,
        **config_clustering_mixed
    }
    config["config_data"]["path_res"] = f"{path_test}test_filter_experiments/"

    config = interpret_config(config)
    log = create_clusterings(config, re_run=True)

    exp = log["log_clustering"]["path_exp"]
    datasets = log["log_data"]["kept_datasets"]

    # -------------- With no constraints ------------------
    filtered_exp, filtered_datasets = filter_experiments(exp)

    # Check types
    assert isinstance(filtered_exp, dict)
    assert isinstance(filtered_datasets, dict)
    assert isinstance(filtered_exp["kept_experiments"], list)
    assert isinstance(filtered_exp["dropped_experiments"], dict)
    assert all(isinstance(v, list) for v in filtered_datasets.values())

    # Check that best q_ref and q_best are present
    # Note that not k-based methods without ref will be ignored here
    # but since we do have some exp with ref for each dataset, then
    # we do have a full list for best_q_ref
    assert len(filtered_exp["best_q_ref"]) == len(datasets)
    assert len(filtered_exp["best_q_best"]) == len(datasets)

    # Check that everything is kept when no constraints are given
    assert len(filtered_exp["kept_experiments"]) == len(exp)
    assert set(filtered_exp["kept_experiments"]) == set(exp)
    assert len(filtered_datasets["kept_datasets"]) == len(datasets)
    assert set(filtered_datasets["kept_datasets"]) == set(datasets)

    # Check that dropped lists are empty when no constraints are given
    assert all(v == [] for v in filtered_exp["dropped_experiments"].values())
    assert len(filtered_datasets["dropped_datasets"]) == 0

    # -------------- With constraints ---------------------
    filtered_exp, filtered_datasets = filter_experiments(
        exp, best_q_ref_only=True
    )

    # Check types
    assert isinstance(filtered_exp, dict)
    assert isinstance(filtered_datasets, dict)
    assert isinstance(filtered_exp["kept_experiments"], list)
    assert isinstance(filtered_exp["dropped_experiments"], dict)
    assert all(isinstance(v, list) for v in filtered_datasets.values())

    # Check that best q_ref and q_best are present
    # Note that not k-based methods without ref will be ignored here
    # but since we do have some exp with ref for each dataset, then
    # we do have a full list for best_q_ref
    assert len(filtered_exp["best_q_ref"]) == len(datasets)
    assert len(filtered_exp["best_q_best"]) == len(datasets)

    # Check that all datasets are kept
    assert len(filtered_datasets["dropped_datasets"]) == 0
    assert len(filtered_datasets["kept_datasets"]) == len(datasets)
    assert set(filtered_datasets["kept_datasets"]) == set(datasets)

    # Assert that there are as many kept experiments as there are datasets
    # since we are keeping only the best experiment for each dataset
    assert len(filtered_exp["kept_experiments"]) == len(datasets)


    # =================== 100% NOT K-BASED =========================
    config = {
        **config_data,
        **config_clustering_indpt_k
    }
    config["config_data"]["path_res"] = f"{path_test}test_filter_experiments/"

    config = interpret_config(config)
    log = create_clusterings(config, re_run=True)

    exp = log["log_clustering"]["path_exp"]
    datasets = log["log_data"]["kept_datasets"]

    # -------------- With no constraints ------------------
    filtered_exp, filtered_datasets = filter_experiments(exp)

    # Check types
    assert isinstance(filtered_exp, dict)
    assert isinstance(filtered_datasets, dict)
    assert isinstance(filtered_exp["kept_experiments"], list)
    assert isinstance(filtered_exp["dropped_experiments"], dict)
    assert all(isinstance(v, list) for v in filtered_datasets.values())

    # Check that best q_ref and q_best are present
    # TODO: best_q_ref not supported with non k-based experiments, it is
    # therefore just empty at the moment instead of having length of
    # len(dataset)
    assert len(filtered_exp["best_q_ref"]) == 0
    assert len(filtered_exp["best_q_best"]) == len(datasets)

    # Check that everything is kept when no constraints are given
    assert len(filtered_exp["kept_experiments"]) == len(exp)
    assert set(filtered_exp["kept_experiments"]) == set(exp)
    assert len(filtered_datasets["kept_datasets"]) == len(datasets)
    assert set(filtered_datasets["kept_datasets"]) == set(datasets)

    # Check that dropped lists are empty when no constraints are given
    assert all(v == [] for v in filtered_exp["dropped_experiments"].values())
    assert len(filtered_datasets["dropped_datasets"]) == 0

    # -------------- With constraints ---------------------
    filtered_exp, filtered_datasets = filter_experiments(
        exp, best_q_best_only=True
    )

    # Check types
    assert isinstance(filtered_exp, dict)
    assert isinstance(filtered_datasets, dict)
    assert isinstance(filtered_exp["kept_experiments"], list)
    assert isinstance(filtered_exp["dropped_experiments"], dict)
    assert all(isinstance(v, list) for v in filtered_datasets.values())

    # Check that best q_ref and q_best are present
    # TODO: best_q_ref not supported with non k-based experiments, it is
    # therefore just empty at the moment instead of having length of
    # len(dataset)
    assert len(filtered_exp["best_q_ref"]) == 0
    assert len(filtered_exp["best_q_best"]) == len(datasets)

    # Check that all datasets are kept
    assert len(filtered_datasets["dropped_datasets"]) == 0
    assert len(filtered_datasets["kept_datasets"]) == len(datasets)
    assert set(filtered_datasets["kept_datasets"]) == set(datasets)

    # Assert that there are as many kept experiments as there are datasets
    # since we are keeping only the best experiment for each dataset
    assert len(filtered_exp["kept_experiments"]) == len(datasets)