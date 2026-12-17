import pytest
from copy import deepcopy

_PATH_DATA = "example_data/formatted/"
_PATH_TEST = "test/"

_CONFIG_DATA = {
    "config_data": {
        "path_data" : f"{_PATH_DATA}barton/",
        "path_res" : "test/",
        "max_n_samples": 1000,
        "max_n_labels": 4,
        "max_n_dims": 10,
        "exclude": ["arrhythmia", "2d-4c-no"],
        "include_only": ["artificial/"]
    },
}

_CONFIG_DATA_TS = {
    "config_data": {
        "path_data" : f"{_PATH_DATA}UCR/",
        "path_res" : "test/",
        "max_n_labels": 4,
    },
}

_CONFIG_CLUSTERING = {
    "config_clustering" : {
        "KMeans" : {
            "k_range" : [1, 4],
            "model" : "sklearn.cluster.KMeans",
            "model_kw" : {
                "random_state" : 221
            },
            "scaler": "sklearn.preprocessing.StandardScaler",
        },
        "Agglomerative-Single" : {
            "k_range" : [1, 4],
            "model": "sklearn.cluster.AgglomerativeClustering",
            "model_kw": {
                "linkage": "single",
                "metric": "euclidean"
            },
            "fit_predict_kw": {},
            "scaler_kw": {}
        },
        "Agglomerative-Ward" : {
            "k_range" : [1, 5],
            "model": "sklearn.cluster.AgglomerativeClustering",
            "model_kw": {
                "linkage": "ward",
                "metric": "euclidean"
            },
            "fit_predict_kw": {},
            "scaler": None,
            "scaler_kw": {}
        },
        "KMedoids" : {
            "k_range" : [1, 4],
            "model": "kmedoids.KMedoids",
            "model_kw": {
                "metric": "euclidean",
                "random_state" : 221,
            },
            "fit_predict_kw": {},
            "scaler": "sklearn.preprocessing.StandardScaler",
            "scaler_kw": {}
        },
    }
}

_CONFIG_CLUSTERING_TS = {
  "config_clustering": {
    "KASBA": {
      "k_range": [
        1,
        4
      ],
      "model": "aeon.clustering.KASBA",
      "scaler": "sklearn.preprocessing.StandardScaler",
    },
    "TimeSeriesKMedoids": {
      "k_range": [
        1,
        4
    ],
    "model": "aeon.clustering.TimeSeriesKMedoids",
    "model_kw" : {
        "random_state" : 221
    },
    "fit_predict_kw": {},
    "scaler": "sklearn.preprocessing.StandardScaler",
    "scaler_kw": {}
    },
    "Agglomerative-Single": {
      "k_range": [
        1,
        4
      ],
      "model": "sklearn.cluster.AgglomerativeClustering",
      "model_kw": {
        "linkage": "single",
        "metric": "pycvi.dist.time_series_metric_with_sklearn"
      },
      "fit_predict_kw": {},
      "scaler_kw": {}
    }
  }
}

_CONFIG_CLUSTERING_MIXED = {
  "config_clustering": {
    "KMeans" : {
        "k_range" : [1, 4],
        "model" : "sklearn.cluster.KMeans",
        "model_kw" : {
            "random_state" : 221
        },
        "scaler": "sklearn.preprocessing.StandardScaler",
        "scaler_kw": {}
    },
    "Agglomerative-Single" : {
        "k_range" : [1, 4],
        "model": "sklearn.cluster.AgglomerativeClustering",
        "model_kw": {
            "linkage": "single",
            "metric": "euclidean"
        },
        "fit_predict_kw": {},
        "scaler_kw": {}
    },
    "KMedoids" : {
        "k_range" : [1, 4],
        "model": "kmedoids.KMedoids",
        "model_kw": {
            "metric": "euclidean",
        },
        "fit_predict_kw": {},
        "scaler": "sklearn.preprocessing.StandardScaler",
        "scaler_kw": {}
    },
    "OPTICS_HDBSCAN": {
      "scaler": "sklearn.preprocessing._data.StandardScaler",
      "scaler_kw": {},
      "model_kw": {
        "M2" : {
          "min_samples": 10,
          "xi": 0.05
        },
      },
      "fit_predict_kw": {
        "M1" : {},
        "M4" : {}
      },
      "model": {
        "M1" : "sklearn.cluster._optics.OPTICS",
        "M2" : "sklearn.cluster._optics.OPTICS",
        "M3" : "sklearn.cluster._optics.OPTICS",
        "M4" : "sklearn.cluster._hdbscan.hdbscan.HDBSCAN"
      },
    },
    "OPTICS_HDBSCAN_letters": {
      "model": {
        "A" : "sklearn.cluster._optics.OPTICS",
        "B" : "sklearn.cluster._optics.OPTICS",
        "C" : "sklearn.cluster._optics.OPTICS",
        "D" : "sklearn.cluster._hdbscan.hdbscan.HDBSCAN"
      },
    },
  }
}


_CONFIG_CLUSTERING_INPDT_K = {
  "config_clustering": {
    "OPTICS_HDBSCAN": {
      "scaler": "sklearn.preprocessing._data.StandardScaler",
      "scaler_kw": {},
      "model_kw": {
        "M1" : {
          "min_samples": 10,
          "xi": 0.05
        },
      },
      "fit_predict_kw": {
        "M1" : {},
        "M4" : {}
      },
      "model": {
        "M1" : "sklearn.cluster._optics.OPTICS",
        "M2" : "sklearn.cluster._optics.OPTICS",
        "M3" : "sklearn.cluster._optics.OPTICS",
        "M4" : "sklearn.cluster._hdbscan.hdbscan.HDBSCAN"
      },
    },
    "OPTICS_HDBSCAN_letters": {
      "model": {
        "A" : "sklearn.cluster._optics.OPTICS",
        "B" : "sklearn.cluster._optics.OPTICS",
        "C" : "sklearn.cluster._optics.OPTICS",
        "D" : "sklearn.cluster._hdbscan.hdbscan.HDBSCAN"
      },
    },
  }
}

_CONFIG_CVI = {
  "config_CVI": {
    "seed": 221,
    "Hartigan": {
      "cvi": "pycvi.cvi.Hartigan"
    },
    "Inertia-sum": {
      "cvi": "pycvi.cvi.Inertia",
      "cvi_kw": {
        "reduction": "sum"
      }
    },
    "Diameter-max": {
      "cvi": "pycvi.cvi.Diameter",
      "cvi_kw": {
        "reduction": "max"
      }
    }
  }
}

_CONFIG_CVI_IDPT_K = {
  "config_CVI": {
    "seed": 221,
    "SF": {
      "cvi": "pycvi.cvi.ScoreFunction",
      "cvi_kw": {
        "cvi_type": "original"
      }
    },
    "Dunn": {
      "cvi": "pycvi.cvi.Dunn",
    },
    "XB": {
      "cvi": "pycvi.cvi.XB",
    }
  }
}


@pytest.fixture
def path_test():
    return _PATH_TEST

@pytest.fixture
def path_data():
    return _PATH_DATA

@pytest.fixture
def config_data():
    return deepcopy(_CONFIG_DATA)

@pytest.fixture
def config_data_ts():
    return deepcopy(_CONFIG_DATA_TS)

@pytest.fixture
def config_clustering():
    return deepcopy(_CONFIG_CLUSTERING)

@pytest.fixture
def config_clustering_ts():
    return deepcopy(_CONFIG_CLUSTERING_TS)

@pytest.fixture
def config_clustering_mixed():
    return deepcopy(_CONFIG_CLUSTERING_MIXED)

@pytest.fixture
def config_clustering_indpt_k():
    return deepcopy(_CONFIG_CLUSTERING_INPDT_K)

@pytest.fixture
def config_cvi():
    return deepcopy(_CONFIG_CVI)

@pytest.fixture
def config_cvi_idpt_k():
    return deepcopy(_CONFIG_CVI_IDPT_K)