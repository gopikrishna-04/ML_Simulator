# ML Learning System Simulator

[![Python](https://img.shields.io/badge/Python-3.9+-3776AB.svg?style=for-the-badge&logo=python&logoColor=white)](https://www.python.org/)
[![Streamlit](https://img.shields.io/badge/Streamlit-1.32+-FF4B4B.svg?style=for-the-badge&logo=streamlit&logoColor=white)](https://streamlit.io/)
[![scikit-learn](https://img.shields.io/badge/scikit--learn-ML-F7931E.svg?style=for-the-badge&logo=scikitlearn&logoColor=white)](https://scikit-learn.org/)
[![Plotly](https://img.shields.io/badge/Plotly-Interactive%20Charts-3F4F75.svg?style=for-the-badge&logo=plotly&logoColor=white)](https://plotly.com/)

An interactive machine learning simulator built with Streamlit and scikit-learn for designing, training, and evaluating classification and regression models. Explore decision boundaries, the bias-variance tradeoff, learning curves, L1 vs L2 regularisation, multi-model comparisons, and exportable PDF reports in real time.

---

## Table of Contents

- [Project Overview](#project-overview)
- [Features](#features)
- [Technology Stack](#technology-stack)
- [Architecture Overview](#architecture-overview)
- [Project Structure](#project-structure)
- [Getting Started](#getting-started)
  - [Prerequisites](#prerequisites)
  - [Installation](#installation)
  - [Running the Project](#running-the-project)
- [Usage](#usage)
- [Screenshots](#screenshots)
- [Author](#author)

---

## Project Overview

**ML Learning System Simulator** provides a hands-on visual environment to understand how machine learning algorithms behave under different data distributions, noise levels, sample sizes, and regularisation strengths.

Users configure a synthetic dataset and model hyperparameters from the sidebar, run a simulation, and inspect diagnostic plots, statistical summaries, and side-by-side classifier comparisons—with one-click PDF report generation powered by ReportLab.

---

## Features

- **Synthetic Dataset Generation**: Generate and inspect `Moons`, `Blobs`, `Classification`, and `Regression` datasets with configurable sample size (`50–600`) and noise level (`0.0–1.0`).
- **Multiple ML Algorithms**:
  - **Classification**: Logistic Regression, K-Nearest Neighbors (KNN), Support Vector Machine (SVM with RBF kernel), and Decision Tree (in comparison panel).
  - **Regression**: Polynomial Regression, Ridge Regression (L2), and Lasso Regression (L1).
- **Interactive Hyperparameter Controls**: Tune polynomial degree / tree depth (`degree`), KNN neighbours (`k`), SVM / Logistic Regression regularisation (`C`), and Ridge / Lasso penalty (`alpha`).
- **Model Performance Diagnostics**: View train/test accuracy and classification reports for classifiers, or $R^2$, RMSE, MAE, and MSE for regressors.
- **Visualizations**:
  - **Decision Boundary & Dataset Plot** for 2D classification tasks.
  - **Regression Fit & Residual Analysis** (Actual vs Predicted and residual plots).
  - **Bias-Variance Tradeoff Curve** showing training vs test error across model complexity.
  - **Learning Curves** tracking cross-validated training and validation scores as sample size grows.
  - **L1 vs L2 Regularisation Comparison** comparing Ridge and Lasso behaviour across `alpha`.
  - **Model Comparison Panel** benchmarking Logistic Regression, KNN, SVM, and Decision Tree side by side.
- **Statistical Feature Analysis**: Compute Pearson correlation, effect size, and p-values between features along with a feature regression line plot.
- **PDF Report Export**: Generate and download a formatted A4 PDF summary containing configuration, performance metrics, and rendered figures via ReportLab.

---

## Technology Stack

| Layer | Technologies |
|---|---|
| **Frontend / UI** | Streamlit (`>=1.32.0`), Custom CSS |
| **Machine Learning** | scikit-learn |
| **Data & Math** | NumPy, Pandas, SciPy |
| **Visualization** | Matplotlib, Plotly |
| **PDF Reporting** | ReportLab |

---

## Architecture Overview

```mermaid
flowchart LR
    A[Streamlit UI<br/>app.py] --> B[Dataset & Boundary Utils<br/>utils.py]
    A --> C[Model Factory<br/>model.py]
    A --> D[Statistical & Fit Analysis<br/>analysis.py]
    B & C & D --> E[scikit-learn / SciPy / Matplotlib / Plotly]
    A --> F[PDF Report Builder<br/>ReportLab]
```

- **`app.py`**: Defines the Streamlit layout, sidebar controls, simulation pipeline, interactive Plotly/Matplotlib sections, and ReportLab PDF export.
- **`utils.py`**: Generates synthetic datasets (`get_dataset`), plots 2D decision boundaries (`plot_decision_boundary`), and computes bias-variance tradeoff curves (`plot_bias_variance`).
- **`model.py`**: Instantiates configured scikit-learn models (`get_model`) and the multi-classifier benchmark suite (`get_all_classifiers`).
- **`analysis.py`**: Performs Pearson correlation analysis (`analyze_data`), computes regression metrics (`get_regression_metrics`), and renders regression fit, regularisation, and model comparison charts.

---

## Project Structure

```text
ML_Simulator_Project/
├── .gitignore
├── README.md
├── analysis.py
├── app.py
├── model.py
├── requirements.txt
├── utils.py
└── screenshots/
    ├── 01_landing_page.jpg
    ├── 02_model_performance.jpg
    ├── 03_bias_variance_tradeoff.jpg
    ├── 04_learning_curves.jpg
    ├── 05_l1_vs_l2_regularisation.jpg
    ├── 06_statistical_analysis.jpg
    ├── 07_pdf_download_section.jpg
    ├── 08_pdf_report_page1.jpg
    ├── 09_pdf_report_page2.png
    ├── 10_pdf_report_page3.jpg
    └── 11_pdf_report_page4.jpg
```

---

## Getting Started

### Prerequisites

- Python 3.9 or higher
- `pip` package manager

### Installation

1. **Clone the repository**
   ```bash
   git clone https://github.com/gopikrishna-04/ML_Simulator.git
   cd ML_Simulator
   ```

2. **Create and activate a virtual environment** (recommended)
   ```bash
   python -m venv .venv
   # Windows
   .venv\Scripts\activate
   # macOS / Linux
   source .venv/bin/activate
   ```

3. **Install dependencies**
   ```bash
   pip install -r requirements.txt
   ```

### Running the Project

Start the Streamlit application:

```bash
streamlit run app.py
```

The app will open automatically in your default browser at `http://localhost:8501`.

---

## Usage

1. Select a **Dataset** (`Moons`, `Blobs`, `Classification`, or `Regression`) from the sidebar.
2. Choose a **Model** compatible with your task.
3. Adjust **Training Size**, **Noise Level**, and model-specific hyperparameters (`Degree`, `K`, `C`, `Alpha`).
4. Click **Run Simulation** to train the model and render all evaluation metrics, diagnostic curves, and comparison charts.
5. Click **Download Full Report (PDF)** at the bottom of the results page to export a PDF summary of your experiment.

---

## Screenshots

### Landing Page & Sidebar Controls
![Landing Page](screenshots/01_landing_page.jpg)

### Model Performance & Metrics
![Model Performance](screenshots/02_model_performance.jpg)

### Bias-Variance Tradeoff
![Bias-Variance Tradeoff](screenshots/03_bias_variance_tradeoff.jpg)

### Learning Curves
![Learning Curves](screenshots/04_learning_curves.jpg)

### L1 vs L2 Regularisation Comparison
![L1 vs L2 Regularisation](screenshots/05_l1_vs_l2_regularisation.jpg)

### Statistical Analysis
![Statistical Analysis](screenshots/06_statistical_analysis.jpg)

### PDF Report Export
![PDF Download Section](screenshots/07_pdf_download_section.jpg)

<details>
<summary>View Exported 4-Page PDF Report Output</summary>

#### Page 1 — Configuration & Model Performance
![PDF Report Page 1](screenshots/08_pdf_report_page1.jpg)

#### Page 2 — Bias-Variance Tradeoff
![PDF Report Page 2](screenshots/09_pdf_report_page2.png)

#### Page 3 — Learning Curve
![PDF Report Page 3](screenshots/10_pdf_report_page3.jpg)

#### Page 4 — L1 vs L2 Regularisation & Statistical Regression Line
![PDF Report Page 4](screenshots/11_pdf_report_page4.jpg)

</details>

---

## Author

**gopikrishna-04**
- GitHub: [@gopikrishna-04](https://github.com/gopikrishna-04)
- Email: gopi45940@gmail.com
