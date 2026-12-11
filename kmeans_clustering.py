
import json
import logging
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler


BASE_DIR = Path(__file__).resolve().parent

logging.basicConfig(
    filename=BASE_DIR / "clustering_errors.log",
    level=logging.ERROR,
    format="%(asctime)s - %(levelname)s - %(message)s"
)


def load_config():
    config_path = BASE_DIR / "config.json"

    with open(config_path, "r", encoding="utf-8") as file:
        config = json.load(file)

    required = [
        "data_file",
        "output_directory",
        "random_state",
        "min_clusters",
        "max_clusters",
        "features"
    ]

    for key in required:
        if key not in config:
            raise ValueError(f"Missing configuration: {key}")

    if config["min_clusters"] < 2:
        raise ValueError("Minimum clusters must be at least 2.")

    if config["max_clusters"] <= config["min_clusters"]:
        raise ValueError("Maximum clusters must exceed minimum clusters.")

    return config


def load_data(config):
    file_path = BASE_DIR / config["data_file"]

    if not file_path.is_file():
        raise FileNotFoundError("Customer dataset not found.")

    data = pd.read_csv(file_path)

    if data.empty:
        raise ValueError("Dataset is empty.")

    features = config["features"]

    missing_columns = [
        col for col in features if col not in data.columns
    ]

    if missing_columns:
        raise ValueError(f"Missing columns: {missing_columns}")

    if data[features].isnull().any().any():
        raise ValueError("Dataset contains missing values.")

    if not all(
        pd.api.types.is_numeric_dtype(data[col])
        for col in features
    ):
        raise ValueError("All clustering features must be numeric.")

    if (data[features] < 0).any().any():
        raise ValueError("Negative feature values are not allowed.")

    return data


def get_output_directory(config):
    output_dir = BASE_DIR / config["output_directory"]

    # Use a different folder if the configured path is a file.
    if output_dir.exists() and not output_dir.is_dir():
        output_dir = BASE_DIR / "level8_outputs"

    output_dir.mkdir(parents=True, exist_ok=True)

    return output_dir


def perform_clustering(data, config, output_dir):
    if not isinstance(data, pd.DataFrame):
        raise TypeError("Input must be a pandas DataFrame.")

    if data.empty:
        raise ValueError("Dataset is empty.")

    if len(data) > 50000:
        raise ValueError("Dataset is too large. Maximum is 50000 rows.")

    features = config["features"]

    if len(data) <= config["min_clusters"]:
        raise ValueError("Not enough records for clustering.")

    if data[features].isnull().any().any():
        raise ValueError("Missing values found.")

    if not all(
        pd.api.types.is_numeric_dtype(data[col])
        for col in features
    ):
        raise ValueError("Features must be numeric.")

    if (data[features] < 0).any().any():
        raise ValueError("Negative values are not allowed.")

    if any(data[col].nunique() < 2 for col in features):
        raise ValueError("Each feature must have at least two unique values.")

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    scaler = StandardScaler()
    scaled_data = scaler.fit_transform(data[features])

    scores = {}

    maximum_k = min(
        config["max_clusters"],
        len(data) - 1
    )

    for k in range(config["min_clusters"], maximum_k + 1):
        model = KMeans(
            n_clusters=k,
            random_state=config["random_state"],
            n_init=10
        )

        labels = model.fit_predict(scaled_data)

        if len(set(labels)) > 1:
            scores[k] = silhouette_score(scaled_data, labels)

    if not scores:
        raise ValueError("Unable to calculate silhouette scores.")

    best_k = max(scores, key=scores.get)
    best_score = scores[best_k]

    final_model = KMeans(
        n_clusters=best_k,
        random_state=config["random_state"],
        n_init=10
    )

    results = data.copy()
    results["Cluster"] = final_model.fit_predict(scaled_data)

    # Silhouette plot
    plt.figure(figsize=(8, 5))
    plt.plot(
        list(scores.keys()),
        list(scores.values()),
        marker="o"
    )
    plt.title("Silhouette Score for Different Cluster Sizes")
    plt.xlabel("Number of Clusters")
    plt.ylabel("Silhouette Score")
    plt.xticks(list(scores.keys()))
    plt.grid(True)
    plt.tight_layout()
    plt.savefig(output_dir / "silhouette_plot.png")
    plt.close()

    # Customer cluster plot
    plt.figure(figsize=(8, 5))
    plt.scatter(
        results["Monthly_Visits"],
        results["Monthly_Spending"],
        c=results["Cluster"],
        cmap="viridis",
        s=80
    )
    plt.title("Library Customer Clusters")
    plt.xlabel("Monthly Visits")
    plt.ylabel("Monthly Spending")
    plt.tight_layout()
    plt.savefig(output_dir / "customer_clusters.png")
    plt.close()

    return results, best_k, best_score


def run_project():
    try:
        config = load_config()
        data = load_data(config)

        print("Library customer dataset loaded successfully.")

        output_dir = get_output_directory(config)

        results, best_k, best_score = perform_clustering(
            data,
            config,
            output_dir
        )

        output_file = output_dir / "clustered_library_customers.csv"
        results.to_csv(output_file, index=False)

        print("\nOptimal number of clusters:", best_k)
        print(f"Best silhouette score: {best_score:.4f}")

        print("\nCustomer cluster counts:")
        print(results["Cluster"].value_counts().sort_index())

        print("\nProcessed dataset saved:", output_file)
        print("Silhouette plot and customer cluster plot saved.")
        print("\nK-Means clustering completed successfully!")

    except Exception as error:
        logging.exception("K-Means clustering failed")
        print("Error:", error)


if __name__ == "__main__":
    run_project()
