
import numpy as np
import pytest
from unittest.mock import patch
from copy import deepcopy

from benchcvi.utils import (write_json)
from benchcvi.log import extract_log_from_text
from benchcvi.config import interpret_config

from benchcvi.exp import (
    create_clusterings, prepare_data, compute_CVI_values, re_use_experiment
)


def test_re_use_experiment():
    # An input without a CVI or clustering log should be rejected.
    with pytest.raises(ValueError):
        re_use_experiment({})

    # A missing experiment file means there is nothing to reuse.
    log_exp = {"log_clustering": {"log_fname": "missing.json"}}
    with patch("benchcvi.exp.os.path.isfile", return_value=False):
        assert re_use_experiment(log_exp) is False

    # A consistent clustering log can be reused.
    log_exp = {"log_clustering": {"log_fname": "existing.json"}}
    with (
        patch("benchcvi.exp.os.path.isfile", return_value=True),
        patch("benchcvi.exp.interpret_dict", return_value={}),
        patch("benchcvi.exp.consistent_log_exp", return_value=True),
    ):
        assert re_use_experiment(log_exp) is True

    # A consistent CVI log can also be reused.
    log_exp = {"log_CVI": {"log_fname": "existing.json"}}
    with (
        patch("benchcvi.exp.os.path.isfile", return_value=True),
        patch("benchcvi.exp.interpret_dict", return_value={}),
        patch("benchcvi.exp.consistent_log_exp", return_value=True),
    ):
        assert re_use_experiment(log_exp) is True

    # re_run forces a consistent log to be recomputed instead of reused.
    log_exp = {"log_clustering": {"log_fname": "existing.json"}}
    with (
        patch("benchcvi.exp.os.path.isfile", return_value=True),
        patch("benchcvi.exp.interpret_dict", return_value={}),
        patch("benchcvi.exp.consistent_log_exp", return_value=True),
    ):
        assert re_use_experiment(log_exp, re_run=True) is False

    # An inconsistent existing log raises unless overwrite or re_run is set.
    log_exp = {"log_clustering": {"log_fname": "existing.json"}}
    with (
        patch("benchcvi.exp.os.path.isfile", return_value=True),
        patch("benchcvi.exp.interpret_dict", return_value={}),
        patch("benchcvi.exp.consistent_log_exp", return_value=False),
    ):
        with pytest.raises(FileExistsError):
            re_use_experiment(log_exp)

    # overwrite allows replacement of an inconsistent log without reusing it.
    log_exp = {"log_clustering": {"log_fname": "existing.json"}}
    with (
        patch("benchcvi.exp.os.path.isfile", return_value=True),
        patch("benchcvi.exp.interpret_dict", return_value={}),
        patch("benchcvi.exp.consistent_log_exp", return_value=False),
    ):
        assert re_use_experiment(log_exp, overwrite=True) is False

    # re_run also allows replacement of an inconsistent log.
    log_exp = {"log_clustering": {"log_fname": "existing.json"}}
    with (
        patch("benchcvi.exp.os.path.isfile", return_value=True),
        patch("benchcvi.exp.interpret_dict", return_value={}),
        patch("benchcvi.exp.consistent_log_exp", return_value=False),
    ):
        assert re_use_experiment(log_exp, re_run=True) is False


def test_prepare_data(config_data):

    config_data["config_data"]["path_data"] = (
        config_data["config_data"]["path_data"].rstrip("/\\")
    )
    config_data["config_data"]["path_res"] = "test/test_prepare_data"
    dir = "test/test_prepare_data"
    config_fname = f"{dir}/config.json"
    write_json(config_fname, config_data)

    # ------------ From a dict ------------
    log = prepare_data(config_data)

    assert isinstance(log, dict)
    assert "config_data" in log
    assert "log_data" in log
    assert log["config_data"] == config_data["config_data"]

    # Make sure that the text log file contain 2 logs and that the last log corresponds to the log dictionary
    l_log_extracted = extract_log_from_text(f"{log['log_data']['log_fname']}.txt")

    assert isinstance(l_log_extracted, list)
    assert len(l_log_extracted) == 2
    assert l_log_extracted[-1] == log

    # --------- From a saved configuration file -----
    log = prepare_data(config_fname)

    assert isinstance(log, dict)
    assert "config_data" in log
    assert "log_data" in log
    assert log["config_data"] == config_data["config_data"]

    # Make sure that the text log file contain 2 logs and that the last log corresponds to the log dictionary
    l_log_extracted = extract_log_from_text(f"{log['log_data']['log_fname']}.txt")

    assert isinstance(l_log_extracted, list)
    assert len(l_log_extracted) == 2
    assert l_log_extracted[-1] == log

def test_create_clusterings(
    config_data, config_clustering, config_clustering_mixed,
    config_data_ts, config_clustering_ts
):

    dir = "test/test_create_clusterings"
    config_fname = f"{dir}/config.json"

    # ------------------ TEST BASED ON K ----------------------

    config = {
        **config_data,
        **config_clustering
    }
    config["config_data"]["path_data"] = (
        config["config_data"]["path_data"].rstrip("/\\")
    )
    config["config_data"]["path_res"] = dir
    write_json(config_fname, config)

    # Using a configuration as a filename
    log = create_clusterings(config_fname,re_run=True)

    # Add default, etc.
    interpreted_config = interpret_config(config)

    assert isinstance(log, dict)
    assert "config_data" in log
    assert "log_data" in log
    assert "log_clustering" in log
    assert "config_clustering" in log
    assert log["config_data"] == interpreted_config["config_data"]
    assert log["config_clustering"] == interpreted_config["config_clustering"]

    # Make sure that the text log file contain 2 logs and that the last log corresponds to the log dictionary
    l_log_extracted = extract_log_from_text(f"{log['log_clustering']['log_fname']}.txt")

    assert isinstance(l_log_extracted, list)
    assert len(l_log_extracted) == 2
    assert l_log_extracted[-1] == log

    # --------------- TEST NOT BASED ON K ----------------------
    config = {
        **config_data,
        **config_clustering_mixed
    }
    config["config_data"]["path_data"] = (
        config["config_data"]["path_data"].rstrip("/\\")
    )
    config["config_data"]["path_res"] = dir

    # Using a configuration as a dict
    log = create_clusterings(config,re_run=True)

    # Add default, etc.
    interpreted_config = interpret_config(config)

    assert isinstance(log, dict)
    assert "config_data" in log
    assert "log_data" in log
    assert "log_clustering" in log
    assert "config_clustering" in log
    assert log["config_data"] == interpreted_config["config_data"]
    assert log["config_clustering"] == interpreted_config["config_clustering"]

    # Make sure that the text log file contain 2 logs and that the last log corresponds to the log dictionary
    l_log_extracted = extract_log_from_text(f"{log['log_clustering']['log_fname']}.txt")

    assert isinstance(l_log_extracted, list)
    assert len(l_log_extracted) == 2
    assert l_log_extracted[-1] == log

    # --------------- TEST TIMES SERIES ----------------------
    config = {
        **config_data_ts,
        **config_clustering_ts
    }
    config["config_data"]["path_data"] = (
        config["config_data"]["path_data"].rstrip("/\\")
    )
    config["config_data"]["path_res"] = dir

    # Using a configuration as a dict
    log = create_clusterings(config,re_run=True)

    # Add default, etc.
    interpreted_config = interpret_config(config)

    assert isinstance(log, dict)
    assert "config_data" in log
    assert "log_data" in log
    assert "log_clustering" in log
    assert "config_clustering" in log
    assert log["config_data"] == interpreted_config["config_data"]
    assert log["config_clustering"] == interpreted_config["config_clustering"]

    # Make sure that the text log file contain 2 logs and that the last log corresponds to the log dictionary
    l_log_extracted = extract_log_from_text(f"{log['log_clustering']['log_fname']}.txt")

    assert isinstance(l_log_extracted, list)
    assert len(l_log_extracted) == 2
    assert l_log_extracted[-1] == log


def test_compute_CVI_values(
    config_data, config_clustering_mixed,
    config_data_ts, config_clustering_ts, config_cvi
):
    # ---------- Preparing folder and config ---------------
    dir = "test/test_compute_CVI_values"

    config_barton = {
        **config_data,
        **config_clustering_mixed,
        **config_cvi
    }

    config_ucr = {
        **config_data_ts,
        **config_clustering_ts,
        **config_cvi
    }

    configs = [config_barton, config_ucr]

    for config in configs:
        config["config_data"]["path_data"] = (
            config["config_data"]["path_data"].rstrip("/\\")
        )
        config["config_data"]["path_res"] = dir

        # Add default, etc.
        interpreted_config = interpret_config(config)

        # ------- Test when re-computing everything --------
        log = compute_CVI_values(
            config, re_run=True,raise_error_incompatible=False
        )

        assert isinstance(log, dict)
        assert "config_data" in log
        assert "log_data" in log
        assert "log_clustering" in log
        assert "config_clustering" in log
        assert "log_CVI" in log
        assert "config_CVI" in log
        assert log["config_data"] == interpreted_config["config_data"]

        # Make sure that the text log file contain 2 logs and that the last log corresponds to the log dictionary
        l_log_extracted = extract_log_from_text(f"{log['log_CVI']['log_fname']}.txt")

        assert isinstance(l_log_extracted, list)
        assert len(l_log_extracted) == 2
        assert l_log_extracted[-1] == log


        # ------- Test when starting from previous log --------
        log_clustering = log["log_clustering"]["log_fname"]
        log_bis = compute_CVI_values(
            config, log_clustering, re_run=False,
            raise_error_incompatible=False,
        )

        # Check that everything that isn't the log_fname or time is the same
        log_bis_copy = log_bis.copy()
        log_copy = log.copy()

        # Remove the log_filename and time from both logs
        del log_copy["log_filename"]
        del log_bis_copy["log_filename"]

        del log_bis_copy["log_CVI"]["log_fname"]
        del log_copy["log_CVI"]["log_fname"]

        del log_bis_copy["log_CVI"]["time"]
        del log_copy["log_CVI"]["time"]

        assert log_bis_copy == log_copy

