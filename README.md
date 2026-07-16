# Customer Segmentation Dashboard

<p align="center">
  <img src="https://img.shields.io/badge/Python-3.9%2B-blue?logo=python&logoColor=white" alt="Python Version">
  <img src="https://img.shields.io/badge/Framework-Streamlit-FF4B4B?logo=streamlit&logoColor=white" alt="Streamlit">
  <img src="https://img.shields.io/badge/ML-scikit--learn-F7931E?logo=scikitlearn&logoColor=white" alt="scikit-learn">
  <img src="https://img.shields.io/badge/License-MIT-green" alt="License">
  <img src="https://img.shields.io/badge/Status-Active-success" alt="Status">
</p>

An interactive, end-to-end web application for unsupervised customer segmentation using K-Means clustering, developed as an individual project for the **Data Science & Artificial Intelligence Internship, IIT Jammu**.

**Author:** Ayush Shukla
**Domain:** Data Science & Artificial Intelligence
**Institution:** Indian Institute of Technology, Jammu

---

## Table of Contents

1. [Abstract](#1-abstract)
2. [Problem Statement](#2-problem-statement)
3. [Key Features](#3-key-features)
4. [Methodology](#4-methodology)
5. [System Architecture](#5-system-architecture)
6. [Technology Stack](#6-technology-stack)
7. [Project Structure](#7-project-structure)
8. [Installation](#8-installation)
9. [Usage Guide](#9-usage-guide)
10. [Input Data Specification](#10-input-data-specification)
11. [Evaluation Metrics](#11-evaluation-metrics)
12. [Results](#12-results)
13. [Limitations](#13-limitations)
14. [Future Enhancements](#14-future-enhancements)
15. [Contributing](#15-contributing)
16. [License](#16-license)
17. [Acknowledgements](#17-acknowledgements)
18. [Contact](#18-contact)

---

## 1. Abstract

Customer segmentation is a foundational technique in targeted marketing, enabling organizations to group customers with similar behavioral and demographic characteristics and design differentiated engagement strategies for each group. This project implements a complete, interactive segmentation pipeline — from data ingestion to clustering, statistical validation, and business interpretation — packaged as a self-service Streamlit dashboard requiring no coding expertise from the end user.

## 2. Problem Statement

Businesses often treat their customer base as a single homogeneous group, resulting in generic marketing strategies that fail to account for meaningful differences in spending behavior, engagement, and loyalty. This project addresses that gap by applying unsupervised machine learning (K-Means clustering) to identify distinct, actionable customer segments and by surfacing the statistical evidence needed to trust and act on those segments.

## 3. Key Features

- **Flexible data ingestion**
  - CSV upload for existing customer datasets
  - Manual single-record entry for ad-hoc analysis
  - Synthetic data generation for demonstration and testing
- **Configurable clustering pipeline**
  - Adjustable number of clusters (k), constrained automatically based on dataset size
  - User-selectable clustering features
  - Automated preprocessing (missing value imputation, standardization)
- **Comprehensive visual analytics**
  - Cluster size distribution (bar and pie charts)
  - Normalized radar chart of cluster profiles
  - Per-feature distribution comparison across clusters (box plots)
  - Dimensionality reduction via PCA (static and interactive scatter plots)
  - Feature correlation heatmap and pairwise relationship plots
- **Statistical validation of cluster quality**
  - Silhouette score and inertia
  - Random Forest–based classification validation with confusion matrix
  - One-vs-rest ROC curves and AUC per cluster
  - Feature importance ranking
- **Business-oriented interpretation**
  - Automatic segment labeling (e.g., Premium Loyal, High-Value, Budget Shopper) with suggested marketing strategy per cluster
- **Exportable outputs**
  - Cluster assignments (CSV)
  - Summary report (TXT)
  - Serialized trained model (PKL)
- **In-app documentation**
  - User guide, technical specification, and metrics glossary, each illustrated with example charts

## 4. Methodology

1. **Data Preprocessing** — Missing numeric values are imputed with column means; selected features are standardized using `StandardScaler` to ensure equal weighting during distance-based clustering.
2. **Clustering** — K-Means (`k-means++` initialization, `n_init=10`, `max_iter=300`, `random_state=42`) partitions customers into *k* segments based on the standardized feature space.
3. **Dimensionality Reduction** — Principal Component Analysis (PCA) projects the standardized feature space into two dimensions for visual inspection of cluster separation.
4. **Cluster Validation** — Since clustering is unsupervised, a supervised Random Forest classifier is trained to predict cluster labels from the same features. High classification accuracy and AUC indicate that the clusters are well-separated and internally consistent, rather than arbitrary.
5. **Interpretation** — Cluster centroids (mean feature values) are used to characterize each segment and map it to an actionable marketing archetype.

## 5. System Architecture

```
┌──────────────────┐     ┌───────────────────┐     ┌────────────────────┐
│   Data Input      │ ──▶ │  Preprocessing     │ ──▶ │  K-Means Clustering │
│ CSV / Manual /     │     │  Imputation +      │     │  (k-means++)        │
│ Synthetic          │     │  StandardScaler    │     │                     │
└──────────────────┘     └───────────────────┘     └─────────┬──────────┘
                                                               │
                          ┌───────────────────┐     ┌─────────▼──────────┐
                          │  Business          │ ◀── │  Validation         │
                          │  Interpretation &   │     │  Silhouette, PCA,   │
                          │  Export             │     │  RF classifier, ROC │
                          └───────────────────┘     └────────────────────┘
```

## 6. Technology Stack

| Layer               | Technology                                             |
|----------------------|----------------------------------------------------------|
| Application / UI      | Streamlit                                                |
| Data Handling         | pandas, NumPy                                            |
| Machine Learning       | scikit-learn (`KMeans`, `PCA`, `RandomForestClassifier`) |
| Visualization          | Matplotlib, Seaborn, Plotly                              |
| Model Persistence      | pickle                                                   |
| Language                | Python 3.9+                                              |

## 7. Project Structure

```
customer-segmentation-dashboard/
├── app.py                 # Main Streamlit application
├── requirements.txt        # Python dependencies
├── README.md               # Project documentation
├── LICENSE                 # License file
├── .gitignore              # Files/folders excluded from version control
└── assets/                 # Screenshots and demo media (optional)
```

## 8. Installation

### Prerequisites

- Python 3.9 or later
- pip package manager

### Setup

```bash
# Clone the repository
git clone https://github.com/<your-username>/<your-repo>.git
cd <your-repo>

# Create and activate a virtual environment (recommended)
python -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt
```

### Running the application

```bash
streamlit run app.py
```

The application will launch in your default browser at `http://localhost:8501`.

## 9. Usage Guide

| Step | Action |
|------|--------|
| 1 | Load data via the **Upload CSV**, **Manual Entry**, or **Sample Data** tab |
| 2 | Configure the number of clusters (k) and select clustering features in the sidebar |
| 3 | Click **Run Segmentation** to execute the pipeline |
| 4 | Review results across the Cluster Distribution, Cluster Profiles, PCA, Correlation, ROC/Confusion Matrix, and Cluster Details tabs |
| 5 | Export cluster assignments, a summary report, or the trained model from the Download Results section |

## 10. Input Data Specification

When uploading a CSV, the following numeric columns are recognized (any subset is acceptable):

| Column                    | Description                        |
|----------------------------|--------------------------------------|
| `age`                      | Customer age                         |
| `annual_income`             | Annual income (currency units)      |
| `spending_score`            | Spending score (1–100)              |
| `purchase_frequency`        | Purchases per month                 |
| `avg_order_value`           | Average order value (currency units)|
| `days_since_last_purchase`  | Recency of last purchase (days)     |
| `loyalty_years`             | Customer tenure (years)             |

Only recognized columns present in the uploaded file become available for feature selection.

## 11. Evaluation Metrics

| Metric              | Range     | Interpretation                                                  |
|----------------------|-----------|-------------------------------------------------------------------|
| Silhouette Score      | −1 to 1   | `> 0.5` good separation · `0.25–0.5` fair · `< 0.25` poor         |
| Inertia               | ≥ 0       | Within-cluster sum of squares; lower is tighter, evaluate via elbow method |
| ROC-AUC               | 0 to 1    | `0.5` random · `> 0.8` strong cluster separability                |

## 12. Results

The dashboard produces segment-level outputs suitable for downstream marketing decision-making, including per-cluster size, statistical profile (mean and standard deviation per feature), and a recommended engagement strategy. Actual results are data-dependent and generated at runtime; no results are hardcoded.

## 13. Limitations

- K-Means assumes roughly spherical, similarly sized clusters and is sensitive to feature scaling and outliers.
- The number of clusters (k) must be specified in advance; the elbow method example in the documentation tab is illustrative, not computed from the loaded dataset.
- Classification validation reflects how separable the current clustering is, not ground-truth segment correctness, since true labels do not exist in unsupervised settings.

## 14. Future Enhancements

- Automated optimal-k selection via elbow/silhouette sweep on the loaded dataset
- Support for alternative clustering algorithms (DBSCAN, Hierarchical Clustering, Gaussian Mixture Models)
- Persistent storage/database integration for larger datasets
- User authentication and saved session history
- Deployment to Streamlit Community Cloud with a public demo link

## 15. Contributing

Contributions are welcome. To propose a change:

1. Fork the repository
2. Create a feature branch: `git checkout -b feature/your-feature`
3. Commit your changes: `git commit -m "Add your feature"`
4. Push to the branch: `git push origin feature/your-feature`
5. Open a Pull Request describing the change

## 16. License

This project is licensed under the MIT License. See [`LICENSE`](LICENSE) for details.

## 17. Acknowledgements

This project was developed as part of the Data Science & Artificial Intelligence Internship program at the Indian Institute of Technology, Jammu.

## 18. Contact

**Ayush Shukla**
Data Science & Artificial Intelligence Internship, IIT Jammu

<p>
  <a href="https://github.com/<your-username>"><img src="https://img.shields.io/badge/GitHub-Profile-181717?logo=github&logoColor=white" alt="GitHub"></a>
  <a href="https://linkedin.com/in/<your-linkedin>"><img src="https://img.shields.io/badge/LinkedIn-Connect-0A66C2?logo=linkedin&logoColor=white" alt="LinkedIn"></a>
</p>
