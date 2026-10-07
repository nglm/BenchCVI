import sklearn
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
import numpy
import os
from copy import deepcopy
import pytest

import pycvi
from pycvi.cvi import Hartigan

from ..config import (
    CONFIG_DATA_BASE, CONFIG_CLUSTERING_BASE,
    CONFIG_CLUSTERING_TIME_SERIES_BASE,
    CONFIG_CVI_BASE, CONFIG_DEFAULT_VALUES, get_exp_config,
    make_base_config, add_default, check_config,
    interpret_config, interpret_config,
    get_mandatory_keys, get_model_ids
)
from ..utils import write_json, load_json
from ..exceptions import ConfigurationError


def test_constants():
    assert isinstance(CONFIG_DATA_BASE, dict)
    assert isinstance(CONFIG_CLUSTERING_BASE, dict)
    assert isinstance(CONFIG_CLUSTERING_TIME_SERIES_BASE, dict)
    assert isinstance(CONFIG_CVI_BASE, dict)
    assert isinstance(CONFIG_DEFAULT_VALUES, dict)

def test_get_mandatory_keys():
    mandatory_keys = get_mandatory_keys()
    assert isinstance(mandatory_keys, dict)
    assert "config_data" in mandatory_keys
    assert "config_clustering" in mandatory_keys
    assert "config_CVI" in mandatory_keys

def test_make_base_config():

    dir = "test/test_make_base_config"
    make_base_config(f"{dir}")
    assert os.path.isfile(f"{dir}/config-data.json")
    assert os.path.isfile(f"{dir}/config-clustering.json")
    assert os.path.isfile(f"{dir}/config-clustering-time_series.json")
    assert os.path.isfile(f"{dir}/config-CVI.json")

def test_add_default(config_clustering_mixed, config_clustering_ts):


    # ----------- Checking with base config ------------
    dir = "test/test_add_default"
    make_base_config(f"{dir}")

    base_config_data = load_json(f"{dir}/config-data.json")
    base_config_clustering = load_json(f"{dir}/config-clustering.json")
    base_config_clustering_ts = load_json(f"{dir}/config-clustering-time_series.json")
    base_config_CVI = load_json(f"{dir}/config-CVI.json")

    # The data and clustering configs should be unchanged after adding
    # default values because their base config they already had values for
    # every key
    config_data_res = add_default(base_config_data)
    assert base_config_data == config_data_res
    assert check_config(config_data_res)

    config_clustering_res = add_default(base_config_clustering)
    assert base_config_clustering == config_clustering_res
    assert check_config(config_clustering_res)

    config_clustering_time_series_res = add_default(base_config_clustering_ts)
    assert base_config_clustering_ts == config_clustering_time_series_res
    assert check_config(config_clustering_time_series_res)


    # ------------- Checking with non complete config ------------------

    # Base config CVI actually omits some default values
    config_cvi_res = add_default(base_config_CVI)
    assert base_config_CVI != config_cvi_res
    assert check_config(config_cvi_res)

    config_clustering_mixed_res = add_default(config_clustering_mixed)
    # Mixed config should be different after added default
    assert config_clustering_mixed_res != config_clustering_mixed
    # And have all required values
    assert check_config(config_clustering_mixed_res)

    config_clustering_ts_res = add_default(config_clustering_ts)
    # Mixed config should be different after added default
    assert config_clustering_ts_res != config_clustering_ts
    # And have all required values
    assert check_config(config_clustering_ts_res)


def test_interpret_config():
    dir = "test/test_interpret_config"
    make_base_config(f"{dir}")
    base_config_clustering = load_json(f"{dir}/config-clustering.json")
    base_config_CVI = load_json(f"{dir}/config-CVI.json")

    config_CVI_interpreted = interpret_config(base_config_CVI)
    config_clustering_interpreted = interpret_config(base_config_clustering)

    assert check_config(config_clustering_interpreted)
    assert check_config(config_CVI_interpreted)
    config_clustering_interpreted
    assert config_CVI_interpreted["config_CVI"]["Hartigan"]["cvi"] == pycvi.cvi.Hartigan
    assert config_CVI_interpreted["config_CVI"]["Hartigan"]["cvi"] == Hartigan
    assert config_clustering_interpreted["config_clustering"]["KMeans"]["model"] == sklearn.cluster.KMeans
    assert config_clustering_interpreted["config_clustering"]["KMeans"]["model"] == KMeans

def test_get_exp_config(
        config_clustering_ts, config_clustering,
        config_cvi, config_data_ts):

    # Test with config data and and config clustering
    config = {
        **config_clustering_ts,
        **config_data_ts
    }

    experiments_clustering = get_exp_config(config)
    expected_experiments_clustering = {
        **config_clustering_ts,
        "config_data" : {}
    }

    assert experiments_clustering == expected_experiments_clustering


    # Test with config clustering and config CVI
    config = {
        **config_clustering,
        **config_cvi
    }
    del config["config_CVI"]["seed"]

    assert get_exp_config(config) == config

def test_get_model_ids(config_clustering_mixed):

    # Mixed config before adding default
    exp_configs = get_exp_config(config_clustering_mixed)

    exp_k = exp_configs["config_clustering"]["KMeans"]
    exp_non_k_1 = exp_configs["config_clustering"]["OPTICS_HDBSCAN"]
    exp_non_k_2 = exp_configs["config_clustering"]["OPTICS_HDBSCAN_letters"]

    model_ids_k = get_model_ids(exp_k)
    assert model_ids_k is None

    model_ids_non_k_1 = get_model_ids(exp_non_k_1)
    assert set(model_ids_non_k_1) == set(["01", "02", "03", "04"])

    model_ids_non_k_2 = get_model_ids(exp_non_k_2)
    assert set(model_ids_non_k_2) == set(["A", "B", "C", "D"])

    with pytest.raises(ConfigurationError):
        get_model_ids(exp_non_k_1, check_consistency=True)

    with pytest.raises(ConfigurationError):
        get_model_ids(exp_non_k_2, check_consistency=True)


    # Mixed config after adding default
    config_clustering_mixed_res = add_default(config_clustering_mixed)
    exp_configs = get_exp_config(config_clustering_mixed_res)

    exp_k = exp_configs["config_clustering"]["KMeans"]
    exp_non_k_1 = exp_configs["config_clustering"]["OPTICS_HDBSCAN"]
    exp_non_k_2 = exp_configs["config_clustering"]["OPTICS_HDBSCAN_letters"]

    model_ids_k = get_model_ids(exp_k)
    assert model_ids_k is None

    model_ids_non_k_1 = get_model_ids(exp_non_k_1, check_consistency=True)
    assert set(model_ids_non_k_1) == set(["01", "02", "03", "04"])

    model_ids_non_k_2 = get_model_ids(exp_non_k_2, check_consistency=True)
    assert set(model_ids_non_k_2) == set(["A", "B", "C", "D"])