"""General utilities for loading, saving, and summarizing datasets.

This module assumes that the data is already formatted as expected, with a file for the data and a file for the labels. For functions specific to Barton's datasets or the UCR dataset, see barton.py or ucr.py.

Functions defined here are general to all datasets.
"""

import os
from pathlib import Path
from typing import Any, Union

import numpy as np
from numpy.typing import NDArray


DataArray = NDArray[np.float64]
LabelArray = NDArray[np.int_]

def get_list_datasets(fname: str) -> list[str]:
    """
    Read a file containing one dataset name per line.

    Parameters
    ----------
    fname : str
        Path to the file with dataset names.

    Returns
    -------
    list[str]
        Dataset names.
    """
    with open(fname) as f:
        datasets = f.read().splitlines()
    return datasets


def write_list_datasets(fname: str, lines: list[str]) -> None:
    """
    Write dataset names to a text file, one per line.

    Parameters
    ----------
    fname : str
        Output file path.
    lines : List[str]
        Dataset names to write.
    """
    p = Path(fname)
    p.parent.mkdir(parents=True, exist_ok=True)

    with open(fname, 'w') as f:
        f.write('\n'.join(lines))


def find_datasets(
    path_data: str,
    include_path_data: bool = False
) -> list[str]:
    """
    Find datasets in a given folder.

    - recursively go through the given folder
    - finds files that ends with `_data.csv` and `_labels.csv` or `_data.tsv` and `_labels.tsv` or `_data.npy` and `_labels.npy`
    - require matching data and label files
    - returns a list of dataset names as ``[path/to/DATASET]``
      with the `_data.ext` but not the `_labels.ext` which is then easy to infer anyway. Originally I wanted to
      have a dictionary with a shortname for the dataset (excluding the
      root of the path to the dataset but there could be issues if a
      given dataset has the same filename in several subfolders)

    This function assumes that the data is already formatted as
    expected with:
    - a file for the data and a file for the labels
    - they share the same extension (csv, tsv, or npy)


    Parameters
    ----------
    path_data : str
        Path to the folder containing datasets.
    include_path_data : bool, optional
        If ``True``, return dataset paths including the ``path_data``
        prefix. Otherwise return paths relative to ``path_data``.

    Returns
    -------
    list[str]
        Dataset paths whose data and label files both exist.
    """
    datasets = []
    extensions = [".csv", ".tsv", ".npy"]
    for root, dirs, files in os.walk(path_data):
        # Convert to Path objects for easier handling
        files = [Path(f) for f in files]

        # Find data and label files based on naming conventions
        data_files = [
            f for f in files
            if f.stem.endswith("_data") and f.suffix in extensions
        ]
        label_fnames = [
            f.name for f in files
            if f.stem.endswith("_labels") and f.suffix in extensions
        ]

        # Keep only data files that have a corresponding label file
        # We could directly replace _data without the extension but it's a bit
        # less safe, in case the pattern "_data" appears somewhere else
        kept_data_fnames = [
            f.name for f in data_files
            if f.name.replace(f"_data{f.suffix}", f"_labels{f.suffix}") in label_fnames
        ]

        # Add full paths to the resulting list
        for f in kept_data_fnames:
            datasets.append(os.path.join(root, f))

    # Remove the path_data prefix from all datasets
    if not include_path_data:
        datasets = [os.path.relpath(d, path_data) for d in datasets]

    return sorted(datasets)

def load_data_labels(
    fname_data: str,
    load_args: dict[str, Any] | None = None,
) -> tuple[DataArray, LabelArray]:
    """
    Load data and labels from .csv, .tsv or .npy files.

    Load classification / clustering datasets with datapoints (X) saved
    as a .csv if X is a 2D array, and as a npy otherwise. Labels (y)
    files ends with the same extension as its corresponding X (so .csv
    or .npy). The filename convention is
    - X: `{dataset_name}_data.{ext}`
    - y: `{dataset_name}_labels.{ext}`

    with matching {dataset_name} and {ext} for a given (X, y) pair.

    Parameters
    ----------
    fname_data : str
        Full filename to the data file (i.e., including the `_data.ext`)
    load_args : dict[str, Any], optional
        Extra keyword arguments forwarded to ``numpy.load`` or
        ``numpy.loadtxt``.

    Returns
    -------
    Tuple[DataArray, LabelArray]
        Data array and labels array loaded from matching ``*_data.ext`` and
        ``*_labels.ext`` files, where `ext` can be "csv", "tsv", or "npy".

    Raises
    ------
    ValueError
        If ``fname_data`` does not use a supported extension.
    """
    # We could directly replace _data without the extension but it's a bit less
    # safe, in case the pattern "_data" appears somewhere else in the path
    ext = Path(fname_data).suffix
    fname_labels = fname_data.replace(f"_data{ext}", f"_labels{ext}")
    if load_args is None:
        load_args = {}

    if ext in [".npy", "npy"]:
        data = np.load(fname_data, **load_args)
        labels = np.load(fname_labels, **load_args)
    elif ext in [".csv", "csv", ".tsv", "tsv"]:
        ext = ext.lstrip(".")
        data = np.loadtxt(fname_data, **load_args)
        labels = np.loadtxt(fname_labels, **load_args)
    else:
        raise ValueError(f"Unsupported extension: {ext}. Use 'csv', 'tsv' or 'npy'.")
    return data, labels


def save_data_labels(
    X: DataArray,
    y: LabelArray,
    fnames_root: str,
    force_npy: bool = False,
    save_args: dict[str, Any] | None = None,
) -> None:
    """
    Save data and labels to .csv or .npy files.

    Save classification / clustering datasets with datapoints (X) saved
    as a .csv if X is a 2D array, and as a npy otherwise. Labels (y)
    files ends with the same extension as its corresponding X (so .csv
    or .npy). The filename convention is
    - X: `{dataset_name}_data.{ext}`
    - y: `{dataset_name}_labels.{ext}`

    with matching {dataset_name} and {ext} for a given (X, y) pair.

    Here ``fnames_root`` should be ``path/to/dataset_name``; the output
    data and label filenames are formed from that stem.

    Parameters
    ----------
    X : DataArray
        Data array to save.
    y : LabelArray
        Label array to save alongside ``X``.
    fnames_root : str
        Output path prefix, excluding the ``_data`` or ``_labels`` suffix and
        file extension.
    force_npy : bool, default=False
        Whether to always save with NumPy's binary ``.npy`` format.
    save_args : dict[str, Any], optional
        Extra keyword arguments forwarded to ``numpy.save`` or
        ``numpy.savetxt``.

    Returns
    -------
    None
        This function writes files to disk and returns nothing.
    """
    p = Path(fnames_root)
    p.parent.mkdir(parents=True, exist_ok=True)
    if save_args is None:
        save_args = {}

    shape = X.shape
    if len(shape) > 2 or force_npy:
        ext = "npy"
    else:
        ext = "csv"

    if ext == "npy":
        np.save(f"{fnames_root}_data.{ext}", X, **save_args)
        np.save(f"{fnames_root}_labels.{ext}", y, **save_args)
    else:
        np.savetxt(f"{fnames_root}_data.{ext}", X, **save_args)
        np.savetxt(f"{fnames_root}_labels.{ext}", y, **save_args)

def filter_datasets(
        datasets: list[str],
        path_data: str = "",
        **constraints: Any,
    ) -> dict[str, Any]:
    """
    Filter datasets based on specified constraints.

    Parameters
    ----------
    datasets : List[str]
        List of dataset names to filter.
    path_data : str, optional
        Path to the folder containing datasets, by default "". By default, `datasets` are assumed to omit `path_data` prefix,
    **constraints : dict
        Constraints to apply for filtering. Possible keys include:
        - 'max_n_samples': Maximum number of samples allowed.
        - 'max_n_labels': Maximum number of labels allowed.
        - 'max_n_dims': Maximum number of dimensions allowed.
        - 'exclude': List of substrings; datasets containing any are excluded.
        - 'include_only': List of substrings; when non-empty, keep datasets
          containing at least one.

    Returns
    -------
    dict[str, Union[List[str], dict[str, List[str]]]]
        Dictionary with ``kept_data_files`` and ``dropped_data_files``
        entries describing which datasets passed each constraint.
    """
    dropped ={
            "max_n_samples": [],
            "max_n_labels": [],
            "max_n_dims": [],
            "exclude": [],
            "include_only": [],
    }
    kept = []

    datasets = sorted(datasets)

    for dataset in datasets:
        # Load the dataset to get its properties
        data, labels = load_data_labels(str(Path(path_data) / dataset))

        data_shape = data.shape
        n_samples = data_shape[0]
        n_dims = data_shape[-1]
        n_labels = len(np.unique(labels))

        keep = True

        # -------------  Apply constraints ---------------
        if n_samples > constraints.get('max_n_samples', float('inf')):
            dropped["max_n_samples"].append(dataset)
            keep = False
        if n_labels > constraints.get('max_n_labels', float('inf')):
            dropped["max_n_labels"].append(dataset)
            keep = False
        if n_dims > constraints.get('max_n_dims', float('inf')):
            dropped["max_n_dims"].append(dataset)
            keep = False
        if any(excl in dataset for excl in constraints.get('exclude', [])):
            dropped["exclude"].append(dataset)
            keep = False
        include_only = constraints.get('include_only', [])
        if include_only and not any(incl in dataset for incl in include_only):
            dropped["include_only"].append(dataset)
            keep = False

        if keep:
            kept.append(dataset)

    filtered_datasets = {
        "kept_data_files": kept,
        "dropped_data_files": dropped,
    }

    return filtered_datasets

def is_time_series(data: np.ndarray) -> tuple[np.ndarray, bool]:
    """
    Determine whether to use time series distance based on data shape.

    Potentially reshape the data if it has a single time step.

    Parameters
    ----------
    data : np.ndarray
        The input data array.

    Returns
    -------
    Tuple[np.ndarray, bool]
        The potentially reshaped data and a boolean indicating whether to use time series distance: ``True`` if data of shape ``(N, T, d)`` with ``T > 1``, ``False`` otherwise.
    """
    # Static data (N, d)
    if len(data.shape) == 2:
        (N, d) = data.shape
        ts_dist = False
    # Time series data (N, T, d)
    elif len(data.shape) == 3:
        (N, T, d) = data.shape
        if T == 1:
            ts_dist = False
            data = np.squeeze(data, axis=1)
        else:
            ts_dist = True
    else:
        raise ValueError(f"Unexpected data shape: {data.shape}")
    return data, ts_dist

def process_labels(labels: LabelArray) -> tuple[LabelArray, int]:
    """
    Encode labels and infer the effective count.

    Parameters
    ----------
    labels : np.ndarray
        Original label values.

    Returns
    -------
    Tuple[np.ndarray, int]
        Encoded labels and the number of effective classes. If each
        sample has a unique label, labels are collapsed to one class.
    """
    N = len(labels)
    # Find unique classes and map them to integers
    labels = labels.flatten()
    classes = np.unique(labels)
    map_classes = {c:i for i,c in enumerate(classes)}
    n_labels = len(classes)

    if n_labels == N:
        n_labels = 1
        new_labels = np.zeros_like(labels, dtype=int)
    else:
        new_labels = np.array(
            [map_classes[label] for label in labels],
            dtype=int)
    return new_labels, n_labels

def summary_stats(data: DataArray, labels: LabelArray) -> dict[str, Any]:
    """
    Compute summary stats of a dataset for sanity check purposes

    Parameters
    ----------
    data : np.ndarray
        The input data array, either of shape ``(N, T, d)`` or ``(N,
        d)``, where N is the number of samples, T is the number of time
        steps (for time series data), and d is the number of
        dimensions/features.
    labels : np.ndarray
        The corresponding labels array.

    Returns
    -------
    dict[str, Any]
        A dictionary containing summary statistics of the dataset:
        - "shape": Shape of the data array.
        - "mean": Mean of the data, List[float], of length d.
        - "std": Standard deviation of the data, List[float], of length d.
        - "min": Minimum values of the data, List[float], of length d.
        - "max": Maximum values of the data, List[float], of length d.
        - "n_labels": Number of unique labels.
        - "datapoints_per_label": Count of datapoints for each unique label.
        - "sum_idx_per_label": Sum of indices for each unique label.
    """
    unique_labels, label_counts = np.unique(labels, return_counts=True)
    label_indices = np.arange(len(labels))
    index_sums = np.array([
        label_indices[labels == label].sum()
        for label in unique_labels
    ])
    data_reshaped = data.reshape(-1, data.shape[-1])

    stats = {
        "shape": list(np.shape(data)),
        "mean": np.mean(data_reshaped, axis=0).tolist(),
        "std": np.std(data_reshaped, axis=0).tolist(),
        "min": np.amin(data_reshaped, axis=0).tolist(),
        "max": np.amax(data_reshaped, axis=0).tolist(),
        "n_labels": len(unique_labels),
        "datapoints_per_label": label_counts.tolist(),
        "sum_idx_per_label": index_sums.tolist(),
    }
    return stats

def all_summary_stats(
    path_data: str,
    datasets: list[str],
) -> dict[str, dict[str, Any]]:
    """
    Compute summary stats for multiple datasets.

    Parameters
    ----------
    path_data : str
        Path to the folder containing datasets.
    datasets : List[str]
        List of dataset names to compute summary stats for.

    Returns
    -------
    dict[str, dict[str, Any]]
        Dictionary mapping dataset names to their summary stats.
    """
    all_stats = {}
    for dataset in datasets:
        data, labels = load_data_labels(str(Path(path_data) / dataset))
        all_stats[dataset] = summary_stats(data, labels)
    return all_stats

