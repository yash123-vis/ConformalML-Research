# ConformalML-Research 🎯

### Statistical Uncertainty Quantification for Reliable Machine Learning

<p align="center">
  <img src="https://img.shields.io/badge/Python-3.10%2B-blue?logo=python" />
  <img src="https://img.shields.io/badge/Domain-Statistical%20Learning-purple" />
  <img src="https://img.shields.io/badge/Framework-MAPIE-green" />
  <img src="https://img.shields.io/badge/Focus-Conformal%20Prediction-orange" />
</p>

---

## About the Project

ConformalML-Research is a research-oriented project exploring conformal prediction and uncertainty quantification in machine learning.

Traditional machine learning models typically produce a point prediction or a probability distribution. However, a prediction alone does not necessarily communicate how uncertain the model is about its output.

Conformal prediction provides a statistical framework for constructing prediction intervals in regression and prediction sets in classification.

The central objective of this project is to investigate how statistical guarantees can improve the reliability and interpretability of machine learning predictions.

The experiments use **MAPIE (Model Agnostic Prediction Interval Estimator)** as the underlying conformal prediction library.

## Research Motivation

Machine learning systems are increasingly used in applications where prediction uncertainty matters.

Examples include:

- Healthcare risk prediction
- Financial forecasting
- Demand estimation
- Classification under uncertainty
- Decision-support systems
- Scientific and statistical modelling

A model may produce a highly confident-looking prediction even when its actual prediction error is large.

Conformal prediction addresses this problem by using a separate conformalization dataset to calibrate prediction intervals or prediction sets.

## What Is Conformal Prediction?

Conformal prediction is a distribution-free framework that uses conformity scores to quantify uncertainty in model predictions.

For regression, it produces an interval:

\[
C(x)=[\hat y(x)-q,\hat y(x)+q]
\]

where:

- \(\hat y(x)\) is the model prediction.
- \(q\) is a calibrated conformity-score quantile.
- \(C(x)\) is the prediction interval.

For classification, it produces a set of plausible labels:

\[
C(x)\subseteq \{1,2,\ldots,K\}
\]

Under the appropriate exchangeability assumptions, conformal prediction provides marginal coverage guarantees.

For example, a 90% target coverage means that the prediction intervals or sets are designed to contain the true outcome for approximately 90% of future observations on average.

This is not a guarantee for every individual observation or every subgroup.

## Conceptual Workflow

```mermaid
flowchart TD
    A["Input Dataset"] --> B["Training Set"]
    A --> C["Conformalization Set"]
    A --> D["Test Set"]
    B --> E["Train ML Model"]
    E --> F["Generate Calibration Predictions"]
    C --> G["Calculate Conformity Scores"]
    F --> G
    G --> H["Estimate Calibration Quantile"]
    H --> I["Construct Prediction Intervals or Sets"]
    D --> I
    I --> J["Evaluate Coverage and Prediction Size"]
```

## Research Areas

| Research Area | Objective |
|---|---|
| Conformal Regression | Construct statistically calibrated prediction intervals |
| Conformal Classification | Generate sets of plausible class labels |
| Uncertainty Quantification | Study uncertainty in machine learning predictions |
| Coverage Analysis | Evaluate empirical coverage against target coverage |
| Interval Efficiency | Investigate the width of prediction intervals |
| Model Comparison | Compare conformal outputs across different estimators |
| Statistical Reliability | Understand assumptions behind coverage guarantees |

## Technology Stack

- Python
- MAPIE
- NumPy
- Pandas
- Scikit-learn
- Matplotlib
- Jupyter Notebook

## Installation

Clone the repository:

```bash
git clone https://github.com/yash123-vis/ConformalML-Research.git
cd ConformalML-Research
```

Create a virtual environment:

```bash
python -m venv .venv
```

Activate it on Windows:

```bash
.venv\Scripts\activate
```

Install the dependencies:

```bash
pip install mapie numpy pandas scikit-learn matplotlib jupyter
```

MAPIE requires Python 3.10 or later and scikit-learn 1.4 or later in its current documentation.

## Example 1: Conformal Regression

The following example demonstrates split conformal regression using MAPIE.

```python
import numpy as np

from sklearn.datasets import make_regression
from sklearn.linear_model import Ridge

from mapie.regression import SplitConformalRegressor
from mapie.utils import train_conformalize_test_split

# Generate a synthetic regression dataset
X, y = make_regression(
    n_samples=1000,
    n_features=5,
    noise=10,
    random_state=42
)

# Separate training, conformalization and test data
X_train, X_conf, X_test, y_train, y_conf, y_test = (
    train_conformalize_test_split(
        X,
        y,
        train_size=0.6,
        conformalize_size=0.2,
        test_size=0.2,
        random_state=42
    )
)

# Train the base regression model
model = Ridge()
model.fit(X_train, y_train)

# Initialize conformal regression
conformal_model = SplitConformalRegressor(
    estimator=model,
    confidence_level=0.90,
    prefit=True
)

# Calibrate the prediction intervals
conformal_model.conformalize(X_conf, y_conf)

# Generate predictions and intervals
y_pred, y_intervals = conformal_model.predict_interval(X_test)

# Extract lower and upper bounds
lower = y_intervals[:, 0, 0]
upper = y_intervals[:, 1, 0]

# Calculate empirical coverage
coverage = np.mean(
    (y_test >= lower) & (y_test <= upper)
)

# Calculate average interval width
mean_width = np.mean(upper - lower)

print("Empirical Coverage:", coverage)
print("Average Interval Width:", mean_width)
```

This example illustrates the regression workflow. The actual numerical results should be obtained by running the experiment.

## Example 2: Conformal Classification

For classification, conformal prediction generates a set of possible labels instead of returning only one predicted class.

The MAPIE classification workflow can be implemented using `SplitConformalClassifier` and a separate conformalization dataset.

## Evaluation Metrics

The project will investigate the following metrics:

| Metric | Purpose |
|---|---|
| Empirical Coverage | Fraction of true outcomes contained in prediction intervals |
| Mean Interval Width | Average size of regression prediction intervals |
| Prediction Set Size | Number of candidate labels per observation |
| Coverage Error | Difference between target and observed coverage |
| Computational Time | Time required for calibration and prediction |

## Planned Experiments

**Experiment 1: Regression Uncertainty**

Compare prediction intervals across different regression estimators.

**Experiment 2: Classification Prediction Sets**

Study prediction-set size and empirical coverage for different classification models.

**Experiment 3: Confidence-Level Analysis**

Investigate how changing the target confidence level affects interval width and coverage.

**Experiment 4: Coverage versus Efficiency**

Examine the trade-off between obtaining wider prediction intervals and achieving the desired coverage.

**Experiment 5: Distribution Shift**

Investigate how changes in the data distribution affect empirical coverage and whether the original conformal guarantees remain applicable.

Results and visualizations will be added after implementation and validation.

## Repository Structure

```text
ConformalML-Research/
│
├── experiments/
│   ├── conformal_regression.py
│   └── conformal_classification.py
│
├── notebooks/
│   └── conformal_prediction_analysis.ipynb
│
├── results/
│
├── images/
│
├── README.md
└── requirements.txt
```

## References

**MAPIE Official Repository:**

https://github.com/scikit-learn-contrib/MAPIE

**MAPIE Documentation:**

https://mapie.readthedocs.io/en/stable/

**Research Foundations:**

1. Vovk, V., Gammerman, A., and Shafer, G. (2005). Algorithmic Learning in a Random World. Springer.

2. Angelopoulos, A. N., and Bates, S. (2023). A Gentle Introduction to Conformal Prediction and Distribution-Free Uncertainty Quantification. Foundations and Trends in Machine Learning.

## Acknowledgements

This project uses MAPIE, an open-source Python library developed by its original contributors.

MAPIE is used as a dependency rather than reproduced as source code in this repository. All independent experiments and modifications will be documented separately.

## Project Status

**Status:** Initial research workspace.

Independent experiments, statistical evaluations, comparative analysis, and visualizations are planned as future contributions.

---

*Exploring statistically reliable machine learning through distribution-free uncertainty quantification.*
