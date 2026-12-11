# Library Management System – K-Means Clustering (Level 8)

## Project Description
This project applies the K-Means Clustering algorithm to a Library Management System dataset. It groups library customers based on their age, monthly visits, books borrowed, and monthly spending.

The Silhouette Score is used to identify the optimal number of clusters.

## Objectives
- Segment library customers into meaningful groups.
- Find the optimal number of clusters using silhouette analysis.
- Visualize clustering results.
- Save processed customer data.
- Automate testing using pytest and GitHub Actions.

## Technologies Used
- Python
- Pandas
- NumPy
- Scikit-learn
- Matplotlib
- Pytest
- GitHub Actions

## Dataset Features
- Customer_ID
- Age
- Monthly_Visits
- Books_Borrowed
- Monthly_Spending

## Methodology
1. Load and validate the dataset.
2. Read project settings from config.json.
3. Standardize numerical features using StandardScaler.
4. Evaluate different cluster counts using Silhouette Score.
5. Select the optimal cluster count.
6. Apply K-Means clustering.
7. Generate visualization plots.
8. Save the clustered dataset.

## Results
- Optimal clusters: 2
- Best Silhouette Score: 0.6247
- Cluster 0: 12 customers
- Cluster 1: 13 customers

## Generated Outputs
The level8_outputs folder contains:
- clustered_library_customers.csv
- silhouette_plot.png
- customer_clusters.png

## Error Handling
The project validates missing files, empty datasets, incorrect data types, missing values, negative values, invalid cluster ranges, and excessively large datasets. Errors are recorded in a log file.

## Automated Testing
Run tests using:

```bash
python -m pytest -v
```

All 9 test cases passed locally.

## Configuration
Project settings are maintained separately in config.json.

## How to Run
1. Install dependencies:

```bash
pip install -r requirements.txt
```

2. Run the project:

```bash
python kmeans_clustering.py
```

3. Run tests:

```bash
python -m pytest -v
```

## Conclusion
The project successfully segments library customers into two clusters using K-Means clustering and silhouette analysis. Automated tests help verify the reliability of the application.