BenchCVI
===============================================================================

Benchmarking of CVIs (Cluster Validity Indices) compatible with static and times series data and clustering methods. The package can also handle both clustering methods that mostly rely on the parameter k (number of clusters) and those that do not require it and evaluate CVIs for both types of clustering methods.

BenchCVI is notably compatible with:

- [PyCVI](https://github.com/nglm/pycvi), where some CVIs are implemented in Python, compatible with static and time-series data, and making it possible to use sklearn clustering methods with time series metrics (for clustering methods that accept a custom metric, such as OPTICS, AgglomerativeClustering, HDBSCAN, etc.)
- [sklearn](https://scikit-learn.org/stable/index.html), where clustering methods for static data are implemented
- [kmedoids](https://python-kmedoids.readthedocs.io/en/latest/), a sklearn-like implementation of the KMedoids algorithm for static data
- [aeon](https://www.aeon-toolkit.org/en/stable/) and [sktime](https://www.sktime.net/docs/users/), where clustering methods for time series data are implemented, as well as time-series distances and average functions.

## Main functions

The only functions needed to run experiments are in `exp.py`: `exp.prepare_data`, `exp.create_clusterings`, and `exp.compute_CVI_values`.

Each of these 3 functions creates main logs. `exp.create_clusterings` and `exp.compute_CVI_values` also create sub-logs, so an interrupted run can be resumed without starting from scratch: BenchCVI checks whether a sub-log already contains the computed clusterings or CVI values.

## Main logs

For example, if the functions were run on 2026-12-17 at 14:45:56, then:

1. `exp.prepare_data` creates `log-data-2026-12-17--14-45-56.json`
2. `exp.create_clusterings` creates `log-clustering-2026-12-17--14-45-56.json`
3. `exp.compute_CVI_values` creates `log-CVI-2026-12-17--14-45-56.json`

These logs contain absolutely __*all the information*__ needed to __*exactly reproduce*__ the run and build on the results in the next steps of the pipeline: 1. `prepare_data`, 2. `create_clusterings`, and 3. `compute_CVI_values`.

## Sub-logs

For example, assuming the configuration file included the `KMeans` clustering method and the `2d-3c-no123_data.csv` dataset:

- `create_clusterings` creates many sub-logs, one per clustering method and dataset, including `KMeans/artificial/2d-3c-no123_data.csv-clustering.json`.
- `compute_CVI_values` creates many sub-logs, one per clustering method and dataset, including `KMeans/artificial/2d-3c-no123_data.csv-CVI.json`.

The sub-logs are used as checkpoints, for example, if a run is suddenly stopped or if we want to build upon a previous run with more clustering methods.

The next time you re-run your pipeline script, BenchCVI will check whether sub-log files already exist with a configuration consistent with your current run. For a given dataset and clustering method or set of CVIs, it will skip recomputing clusterings or CVI values if the configuration of the existing sub-log matches your current run. Otherwise, it will generate the clusterings or compute the CVI values for that dataset and those clustering methods or CVIs, and save a new sub-log file.

## Config

You can see examples of config files in `benchcvi.tests.conftest.py` or `benchcvi.config.py`. The config file basically specifies:
- in `config_data`: where your data is and where you want the results to be;
- in `config_clustering`: what parameters to use for PyCVI's `generate_all_clusterings` function;
- in `config_CVI`: which CVIs to use and what parameters to use for each PyCVI CVI.

## Note

**Since a given log contains all the information needed to reproduce its associated run, it necessarily contains __a lot of information__.** In this section, we give some examples of what the logs contain.

### In short `log-CVI` > `config_CVI`, and `log-clustering` > `config_clustering`, and `log-data` > `config_data`

Since a given log contains all the information needed to reproduce its associated run, it necessarily contains the config used to run the pipeline.

### In short `log-CVI` > `log-clustering` > `log-data`

Since a given log contains all the information needed to reproduce a run, `log-clustering-2026-12-17--14-45-56.json` necessarily contains all the information from the `log-data-2026-12-17--13-00-00.json` file it built upon. Similarly, `log-CVI-2026-12-17--16-00-00.json` contains all the information from the `log-clustering-2026-12-17--14-45-56.json` file it built upon.

Alternatively, you can start from a config file that contains all the information for `config_data`, `config_clustering`, and `config_CVI`, and run `exp.compute_CVI_values` directly without first calling `exp.create_clusterings` and `exp.prepare_data`.

### In short `KMeans/artificial/2d-3c-no123_data.csv-CVI.json` > `KMeans/artificial/2d-3c-no123_data.csv-clustering.json`

Again, since a given log contains all the information needed to reproduce a run, the CVI sub-log `KMeans/artificial/2d-3c-no123_data.csv-CVI.json` necessarily contains all the information from the clustering sub-log `KMeans/artificial/2d-3c-no123_data.csv-clustering.json` that it built upon.