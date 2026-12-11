
import json
import pandas as pd
import pytest

from kmeans_clustering import (
    load_config,
    load_data,
    perform_clustering
)


@pytest.fixture
def sample_config():
    return {
        "data_file": "library_customers.csv",
        "output_directory": "outputs",
        "random_state": 42,
        "min_clusters": 2,
        "max_clusters": 5,
        "features": [
            "Age",
            "Monthly_Visits",
            "Books_Borrowed",
            "Monthly_Spending"
        ]
    }


@pytest.fixture
def sample_data():
    return pd.DataFrame({
        "Age": [20, 22, 45, 50, 30, 35],
        "Monthly_Visits": [12, 15, 3, 4, 8, 7],
        "Books_Borrowed": [8, 10, 2, 3, 6, 5],
        "Monthly_Spending": [500, 650, 150, 200, 400, 350]
    })


def test_load_config():
    config = load_config()
    assert "features" in config
    assert config["min_clusters"] >= 2


def test_load_data():
    config = load_config()
    data = load_data(config)
    assert not data.empty
    assert len(data) == 25


def test_clustering_runs(sample_data, sample_config, tmp_path):
    results, best_k, score = perform_clustering(
        sample_data, sample_config, tmp_path
    )

    assert "Cluster" in results.columns
    assert best_k >= 2
    assert -1 <= score <= 1


def test_empty_dataset(sample_data, sample_config, tmp_path):
    empty_data = sample_data.iloc[0:0]

    with pytest.raises(ValueError, match="empty"):
        perform_clustering(empty_data, sample_config, tmp_path)


def test_wrong_type(sample_config, tmp_path):
    with pytest.raises(TypeError):
        perform_clustering(
            ["wrong", "input"], sample_config, tmp_path
        )


def test_missing_values(sample_data, sample_config, tmp_path):
    sample_data.loc[0, "Age"] = None

    with pytest.raises(ValueError, match="Missing"):
        perform_clustering(sample_data, sample_config, tmp_path)


def test_negative_values(sample_data, sample_config, tmp_path):
    sample_data.loc[0, "Age"] = -10

    with pytest.raises(ValueError, match="Negative"):
        perform_clustering(sample_data, sample_config, tmp_path)


def test_large_dataset(sample_data, sample_config, tmp_path):
    large_data = pd.concat(
        [sample_data] * 9000,
        ignore_index=True
    )

    assert len(large_data) == 54000

    with pytest.raises(ValueError, match="too large"):
        perform_clustering(large_data, sample_config, tmp_path)


def test_invalid_cluster_range(sample_data, sample_config, tmp_path):
    invalid_config = sample_config.copy()
    invalid_config["min_clusters"] = 10

    with pytest.raises(ValueError, match="Not enough"):
        perform_clustering(sample_data, invalid_config, tmp_path)
