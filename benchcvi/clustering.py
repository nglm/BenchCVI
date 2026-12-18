"""Helpers for running and filtering clustering experiments."""

import os

from math import exp, inf
from pycvi.vi import variation_information
from typing import Any, Union

from .utils import interpret_dict

def f_quality(VI: float) -> float:
    """
    Quality of a clustering.

    The quality of a predicted clustering is based on the VI between
    a reference and predicted clusterings. We define the quality as:

    :math:`quality = exp(-2*VI)`

    Which means that the quality is between 0 and 1, with higher quality
    values meaning better clusterings.

    Parameters
    ----------
    VI : float
        The Variation of Information between the 2 clusterings.

    Returns
    -------
    float
        The quality of the predicted clustering.
    """
    return exp(-2*VI)


def compute_VI_quality(
    ref_clusters: Any,
    clusterings: dict[Any, Any],
) -> tuple[dict[Any, float | None], dict[Any, float]]:
    """
    Compute VI and quality for each predicted clustering.

    Parameters
    ----------
    ref_clusters : array-like
        The reference clusters.
    clusterings : dict[Any, Any]
        A dictionary of predicted clusterings, where keys are clustering
        identifiers (number of clusters or a string id) and values are
        the predicted labels.

    Returns
    -------
    tuple[dict[Any, float | None], dict[Any, float]]
        Two dictionaries keyed like ``clusterings``: the first contains
        VI values, and the second contains quality scores.
    """
    # ------------------------ Compute VIs ------------------------------
    # Compute VI between the reference clustering and each clustering
    # obtained with the different clustering methods with the
    # real number of clusters
    VIs = {}
    qualities = {}

    for key, clustering in clusterings.items():
        if clustering is None:
            VIs[key] = None
        else:
            VIs[key] = variation_information(ref_clusters, clustering)
            qualities[key] = f_quality(VIs[key])
    return VIs, qualities

def decompose_exp_fname(
        exp_fname: str,
    ) -> tuple[str, str]:
    """
    From an experiment filename to clustering method and dataset.

    We assume that the experiment filenames are in the format:

    ``path/to/res/clustering_name/path/to/dataset-clustering.json`` or ``path/to/res/clustering_name/path/to/dataset-CVI.json``

    and we assume that the clustering_name doesn't contain any `/` character.

    Note that path_data doesn't appear in the experiment filenames, only the path to the dataset relative to path_data.

    Parameters
    ----------
    exp_fname : str
        An experiment filename.

    Returns
    -------
    tuple[str, str]
        A tuple containing the clustering method and dataset.
    """
    return decompose_exp_fnames([exp_fname])[0]

def decompose_exp_fnames(
        exp_fnames: list[str],
    ) -> list[tuple[str, str]]:
    """
    From a list of experiment filenames to clustering methods and datasets.

    We assume that the experiment filenames are in the format:

    ``path/to/res/clustering_name/path/to/dataset-clustering.json`` or ``path/to/res/clustering_name/path/to/dataset-CVI.json``

    and we assume that the clustering_name doesn't contain any `/` character.

    Note that path_data doesn't appear in the experiment filenames, only the path to the dataset relative to path_data.

    Parameters
    ----------
    exp_fnames : list
        A list of experiment filenames.

    Returns
    -------
    list[tuple[str, str]]
        A list of tuples containing the clustering methods and datasets.
    """

    path_res = os.path.commonpath(exp_fnames)

    result = []

    for fname in exp_fnames:
        # Remove the common result root, then its separator, from the path.
        no_path_res = fname.split(path_res)[-1][1:]

        clustering_method, path_fname = no_path_res.split("/", 1)
        if path_fname.endswith("-clustering.json"):
            path_dataset = path_fname[:-len("-clustering.json")]
        elif path_fname.endswith("-CVI.json"):
            path_dataset = path_fname[:-len("-CVI.json")]
        result.append((clustering_method, path_dataset))
    return result

def group_exp_by_dataset(exp_fnames: list[str]) -> dict[str, list[str]]:
    """
    Group experiments by dataset.

    Note that the root of the datasets (path_data) is not included here

    The dictionary is sorted by dataset name (yes, I am aware that
    dictionaries are not really ordered, it's just a plus) and the list
    of experiments for each dataset is sorted by experiment filename.

    Parameters
    ----------
    exp_fnames : list
        A list of experiment filenames.

    Returns
    -------
    dict
        A dictionary where keys are datasets and values are sorted lists
        of experiment filenames.
    """
    # decompose experiments (clustering_method, path_dataset)
    decomposed_exp = decompose_exp_fnames(exp_fnames)

    # Find all datasets
    datasets = set([path_dataset for _, path_dataset in decomposed_exp])
    datasets = sorted(list(datasets))

    # Group experiments by dataset
    grouped_exp = {}
    for d in datasets:
        grouped_exp[d] = sorted([
            fname for fname, decomp_exp in zip(exp_fnames, decomposed_exp)
            if decomp_exp[1] == d
        ])

    return grouped_exp

def filter_experiments(
        exp_fnames: list[str],
        **constraints: Any,
    ) -> tuple[dict[str, Any], dict[str, list[str]]]:
    """
    Filter experiments (and datasets) based on clustering quality.

    Note that if both "best_q_ref" and "best_q_best" are set to True,
    then only the experiments that are the best for both reference and
    best qualities will be kept.

    If you want to be able to filter both based on the best q_best and
    q_ref then you should call this function twice, once with
    best_q_ref=True and once with best_q_best=True, and then take the
    intersection of the two sets of kept experiments.

    Possible constraints include:

    - `best_q_ref_only` : bool, optional: Keep only the best clustering
    method per dataset based on the reference quality (default: False).
    Note: TODO: this is working only for k-based clustering
    - `best_q_best_only` : bool, optional: Keep only the best clustering
    method per dataset based on the best quality (default: False)
    - `quality_ref_min` : float, optional: Keep only experiments with a
    quality_ref above a given threshold if given (default: 0). Note:
    TODO: this is working only for k-based clustering
    - `quality_best_min` : float, optional: Keep only experiments with a
    quality_best above a given threshold if given (default: 0)

    **IMPORTANT**: At the moment, it is recommended to actually give no
    constraints.

    Parameters
    ----------
    exp_fnames : list[str]
        A list of experiment filenames.
    **constraints : dict
        Constraints to filter experiments.

    Returns
    -------
    tuple[dict[str, Any], dict[str, list[str]]]
        A tuple containing two dictionaries: ``filtered_exp``,
        ``filtered_datasets``.

        ``filtered_exp`` contains 4 keys:

        - ``best_q_ref_exp_files``: a list of experiment filenames which
          had the best reference quality (among all experiments on the
          same dataset) for each dataset. In the case of clustering
          methods based on k, `best_q_ref` refers as the best quality
          (among the experiments) of the clustering assuming the correct
          number of clusters. If the different clusterings are not
          mainly based on k, then ``best_q_ref`` is only applicable if
          the reference clustering is known, which has not yet been
          implemented yet, therefore ``best_q_ref_exp_files`` is set as
          an empty list. (TODO: this is working only for k-based
          clustering).
        - ``best_q_best_exp_files``: a list of experiment filenames
          which had the best overall quality (among all experiments on
          the same dataset) for each dataset. This may or may not be the
          same as ``best_q_ref_exp_files``.
        - ``kept_exp_files``: A list of kept experiment filenames,
          satisfying the given constraints. If no constraint was given,
          then should contain all datasets.
        - ``dropped_exp_files``: A dictionary of list of dropped
          experiments with reasons for dropping them. It has 4 keys:

            - `not_best_q_ref`: Empty if ``best_q_ref_only``was not
              provided or set to ``False``. Otherwise a list of dropped
              experiment filenames whose reference quality is not the
              best for the dataset.  Note: TODO: this is working only
              for k-based clustering
            - `not_best_q_best`: Empty if ``best_q_best_only``was not
              provided or set to ``False``. Otherwise a list of dropped
              experiment filenames whose best quality is not the
              best for the dataset.
            - `quality_ref_min`:  Empty if ``quality_ref_min`` was not
              provided or set to ``0``. Otherwise a list of dropped
              experiment filenames whose reference quality is below the
              ``quality_ref_min`` threshold. Note: TODO: this is working
              only for k-based clustering
            - `quality_best_min`: Empty if ``quality_best_min`` was not
              provided or set to ``0``. Otherwise a list of dropped
              experiment filenames whose best quality is below the
              ``quality_best_min`` threshold

        - The second dictionary contains the kept and dropped datasets.
            - `kept_data_files`: a list of kept dataset names
            - `dropped_data_files`: a list of dropped dataset names

    """

    kept_data_files = []
    dropped_data_files = []

    kept_exp = []
    best_q_ref = []
    best_q_best = []
    dropped_exp = {
        "not_best_q_ref": [],     # TODO: Works only for k-based
        "not_best_q_best": [],
        "quality_ref_min" : [],   # TODO: Works only for k-based
        "quality_best_min" : [],
    }

    # Group experiments by dataset {dataset: [exp_fnames]}
    grouped_exp = group_exp_by_dataset(exp_fnames)

    # For each dataset, go through all its experiments and filter
    for dataset, exps in grouped_exp.items():

        # Qualities for reference and best clusterings for this dataset
        qualities_ref = []
        qualities_best = []
        keeps = []

        # Go through all experiments for this dataset, find their VIs
        for exp in exps:

            # Keep this experiment unless a later check gives a reason to drop it.
            keep = True

            # Load the experiment
            exp_log = interpret_dict(exp)
            d = exp_log["info_dataset"]["dataset_name"]
            k_ref = exp_log["info_dataset"][d]["n_labels"]
            key_q_best = exp_log["log_clustering"]["k_q_best"]

            # Find ref and best qualities for this experiment
            quality_best = exp_log["log_clustering"]["qualities"][key_q_best]
            qualities_best.append(quality_best)

            # TODO: Note that if the clustering was not based on k, then
            # k_ref cannot be found in exp_log["log_clustering"]["qualities"]
            if k_ref in exp_log["log_clustering"]["qualities"]:
                quality_ref = exp_log["log_clustering"]["qualities"][k_ref]
                qualities_ref.append(quality_ref)
            else:
                quality_ref = float(inf)


            # Drop based on quality thresholds if constraint is given
            if quality_ref < constraints.get("quality_ref_min", 0):
                dropped_exp["quality_ref_min"].append(exp)
                keep = False
            if quality_best < constraints.get("quality_best_min", 0):
                dropped_exp["quality_best_min"].append(exp)
                keep = False

            keeps.append(keep)


        # Find the experiment with the best reference quality.
        # Note that at the moment, for methods not based on k qualities_ref
        # is empty
        # TODO: Adapt to the case not based on k
        if qualities_ref:
            best_q_ref_idx = max(enumerate(qualities_ref), key=lambda x: x[1])[0]
            best_q_ref.append(exps[best_q_ref_idx])

            # Drop based on best reference quality if constraint is given
            if constraints.get("best_q_ref_only", False):
                for i, exp in enumerate(exps):
                    if i != best_q_ref_idx:
                        dropped_exp["not_best_q_ref"].append(exp)
                        keeps[i] = False

        # Find the experiment with the best overall quality.
        best_q_best_idx = max(enumerate(qualities_best), key=lambda x: x[1])[0]
        best_q_best.append(exps[best_q_best_idx])

        # Drop experiments that do not have the best overall quality.
        if constraints.get("best_q_best_only", False):
            for i, exp in enumerate(exps):
                if i != best_q_best_idx:
                    dropped_exp["not_best_q_best"].append(exp)
                    keeps[i] = False

        # Now add kept experiments for this dataset to the kept_exp list
        for i, exp in enumerate(exps):
            if keeps[i]:
                kept_exp.append(exp)

        # Keep this dataset if at least one experiment was kept for this dataset
        if any(keeps):
            kept_data_files.append(dataset)
        else:
            dropped_data_files.append(dataset)

    filtered_exp = {
        "best_q_ref_exp_files" : best_q_ref,
        "best_q_best_exp_files" : best_q_best,
        "kept_exp_files": kept_exp,
        "dropped_exp_files": dropped_exp,
    }

    filtered_datasets = {
        "kept_data_files": kept_data_files,
        "dropped_data_files": dropped_data_files,
    }
    return filtered_exp, filtered_datasets
