"""Helpers for downloading and converting Barton benchmark datasets."""

import io
import urllib.request
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy.io import arff

from .data import DataArray, LabelArray, process_labels

URL_ROOT: str = "https://raw.githubusercontent.com/nglm/clustering-benchmark/master/src/main/resources/datasets/"

# Just one cluster
UNIMODAL: list[str] = [
    "birch-rg1.arff", "birch-rg2.arff",
    "golfball.arff",
]
# No class column in the data
UNLABELED: list[str] = [
    # artificial
    "birch-rg1.arff", "birch-rg2.arff",
    "birch-rg3.arff",
    "mopsi-finland.arff", "mopsi-joensuu.arff",
    "s-set3.arff", "s-set4.arff",

    # real-world
    "water-treatment.arff",
]

# Unknown number of clusters
UNKNOWN_K: list[str] = [
    # artificial
    "birch-rg3.arff",
    "mopsi-finland.arff", "mopsi-joensuu.arff",
    "s-set3.arff", "s-set4.arff",

    # real-world
]

# Datasets removed, for various reasons (e.g. missing data)
INVALID: list[str] = [
    #"segment.arff",
    # Contains missing values.
    'dermatology.arff',
    "water-treatment.arff",
    # give ARFF parser error: "String attributes not supported yet, sorry".
    "yeast.arff",
]

# N_SAMPLES_MAX = 10000

# # Too many labels
# # (More than 20 in non-time series data, more than 15 in UCR)
# TOO_MANY_LABELS = [
#     # artificial
#     "D31.arff", "fourty.arff",
#     # real-world
#     "cpu.arff", "letter.arff",
# ]

# # Too many samples
# # (More than 10000)
# TOO_MANY_SAMPLES = [
#     # artificial
#     "mopsi-finland.arff", "birch-rg3.arff", "birch-rg2.arff",
#     "birch-rg1.arff",
#     # real-world
#     "letter.arff",
# ]

def get_list_datasets_from_github(
        data_source: str = "artificial",
        with_unknown_k: bool = True,
        with_invalid: bool = True,
    ) -> list[str]:
    """
    Get the list of datasets from the GitHub repository.

    Parameters
    ----------
    data_source : str, optional
        Dataset list to fetch, typically ``"artificial"`` or
        ``"real-world"``.
    with_unknown_k : bool, optional
        If ``False``, exclude datasets whose number of clusters is not
        known in advance, except unimodal datasets.
    with_invalid : bool, optional
        If ``False``, exclude datasets listed in :data:`INVALID`.

    Returns
    -------
    list[str]
        Dataset filenames published in the remote repository after the
        requested filters are applied.
    """
    all_datasets = []
    for line in urllib.request.urlopen(f"{URL_ROOT}{data_source}.txt"):
        all_datasets.append(line.decode('utf-8').strip())

    if not with_unknown_k:
        all_datasets = [
            f for f in all_datasets
            if not (f in UNKNOWN_K and f not in UNIMODAL)
        ]
    if not with_invalid:
        all_datasets = [f for f in all_datasets if f not in INVALID]

    return all_datasets

def arff_from_github(
    url: str,
    verbose: bool = False,
) -> tuple[DataArray | None, arff.MetaData | Exception]:
    """
    Load an ARFF dataset from a URL.

    Parameters
    ----------
    url : str
        URL pointing to an ARFF file.
    verbose : bool, optional
        If True, print the HTTP status code, by default False.

    Returns
    -------
    tuple[np.ndarray | None, arff.MetaData | Exception]
        Parsed ARFF data and metadata when successful. If downloading or
        parsing fails, returns ``(None, exception)``.
    """
    try:
        with urllib.request.urlopen(url, timeout=1) as response:
            if verbose:
                print(response.status, flush=True)
            arff_data = io.StringIO(response.read().decode('utf-8'))
            data, meta = arff.loadarff(arff_data)
    except Exception as ex:
        print(ex, flush=True)
        return None, ex
    return data, meta

def load_data_from_github(
    url: str,
    with_labels: bool = True
) -> tuple[DataArray, LabelArray | None, arff.MetaData | Exception]:
    """
    Return data, labels, and metadata from a GitHub ARFF URL.

    Non-numerical variables are ignored.

    Parameters
    ----------
    url : str
        URL of the dataset.
    with_labels : bool, optional
        If True, include labels from the ``class`` column, by default
        True.

    Returns
    -------
    tuple[np.ndarray, np.ndarray | None, arff.MetaData | Exception]
        Numeric data, optional labels, and either ARFF metadata or the
        exception returned by :func:`arff_from_github`.
    """
    data, meta = arff_from_github(url)
    df = pd.DataFrame(data)
    # We keep only numerical variables
    data_col = [
        c for c, t in zip(df.columns, df.dtypes)
        if (str(c).lower() != "class") and t in ["float", "int"]
    ]
    class_col = [c for c in df.columns if str(c).lower() == "class"]
    # Get only data, not the labels and convert to numpy
    if with_labels:

        data = df[data_col].to_numpy()
        labels = df[class_col].to_numpy()
    else:
        data = df[data_col].to_numpy()
        labels = None
    return data, labels, meta



def get_data_labels(
    fname: str,
    url: str,
) -> tuple[DataArray, LabelArray | None, arff.MetaData | Exception]:
    """
    Get a dataset, labels, and metadata from GitHub.

    It is important to keep fname and url separate, as fname is used to
    check if the dataset is in the UNLABELED or UNIMODAL lists.

    Labels are ``None`` when the dataset has no original labels and cannot
    be assumed to be unimodal.

    Parameters
    ----------
    fname : str
        Dataset filename.
    url : str,
        URL for the dataset

    Returns
    -------
    tuple[np.ndarray, np.ndarray | None, arff.MetaData | Exception]
        Data, optional labels, and either ARFF metadata or the exception
        returned by :func:`arff_from_github`. Labels are synthesized as a
        single class for known unimodal datasets.
    """
    n_labels = None

    # If the dataset is in the UNLABELED list, we don't expect labels
    # But it could be unimodal, in which case we set n_labels to 1
    if fname in UNLABELED:
        with_labels = False       # No labels originally provided
        if fname in UNIMODAL:
            n_labels = 1
        else:
            n_labels = None
    else:
        with_labels = True        # Labels originally provided

    # Labels remain None when they were absent and the dataset is not known to be unimodal.
    data, labels, meta = load_data_from_github(
        url + fname, with_labels=with_labels
    )

    # If there were labels originally provided
    if with_labels:
        labels, n_labels = process_labels(labels)
    # If there were no labels provided but we know it's unimodal
    # Then create a unique class
    elif n_labels == 1:
        label_shape = (len(data), )
        labels = np.zeros(label_shape, dtype=int)

    return data, labels, meta

def save_data_labels_from_github(
    dataset_names: list[str],
    path_data: str = "./",
    data_source: str = "artificial",
    save_kwargs: dict[str, Any] | None = None,
) -> None:
    """
    Save data and labels from GitHub to CSV files.

    Parameters
    ----------
    dataset_names : list[str]
        Dataset filenames to download.
    path_data : str, optional
        Destination directory where ``*_data.csv`` and ``*_labels.csv``
        files will be written.
    data_source : str, optional
        Dataset collection to read from under :data:`URL_ROOT`.
    save_kwargs : dict[str, Any], optional
        Extra keyword arguments forwarded to ``numpy.savetxt``.

    Returns
    -------
    None
        This function writes CSV files to disk and returns nothing.
    """
    Path(path_data).mkdir(parents=True, exist_ok=True)
    if save_kwargs is None:
        save_kwargs = {}

    for d in dataset_names:
        data, labels, meta = get_data_labels(
            fname=d, url=f"{URL_ROOT}{data_source}/"
        )

        # ".with_suffix("")" just removes the file extension
        dataset_stem = Path(d).with_suffix("")

        np.savetxt(
            Path(path_data) / f"{dataset_stem}_data.csv",
            data, **save_kwargs
        )
        np.savetxt(
            Path(path_data) / f"{dataset_stem}_labels.csv",
            labels, **save_kwargs
        )