# Gradient Descent for Linear Regression

A from-scratch implementation of gradient descent algorithms applied to linear regression, built on the classic Life Satisfaction vs. GDP per capita dataset.

## Overview

This project implements and compares three variants of gradient descent — **Batch**, **Minibatch**, and **Stochastic** — along with **early stopping regularization** and **learning curve visualization**. All math is implemented using NumPy (no high-level ML libraries for the core algorithms).

## Dataset

The [Life Satisfaction dataset](https://github.com/ageron/data/raw/main/lifesat/lifesat.csv) contains GDP per capita (USD) and life satisfaction scores for 27 countries, sourced from Aurélien Géron's *Hands-On Machine Learning* companion data.

## Contents

| File | Description |
|---|---|
| `hw3_solution.ipynb` | Main notebook — all implementations and visualizations |

## Implementations

### Part 1 — Minibatch Gradient Descent
- Added `batch_size` as a hyperparameter alongside learning rate and max epochs
- Data is randomly shuffled at the start of every epoch
- Each instance is used exactly once per epoch
- Incomplete final batches are skipped

### Part 2 — Learning Curve Visualization
- Train/test split (80/20)
- Test MSE is recorded after every epoch
- Learning curves plotted for multiple hyperparameter combinations (high/low learning rate, high/low epochs)

### Part 3 — Early Stopping
- Training halts when validation loss fails to improve for `tolerance` consecutive epochs
- `tolerance` is a tunable hyperparameter
- Red dashed line on the learning curve marks the stopping point

### Part 4 — Gradient Descent Comparison
- Side-by-side learning curves for batch sizes: 1 (SGD), 4, 8, and full batch
- Analysis of noise vs. stability trade-offs across batch sizes

## Key Results

- Minibatch gradient descent (batch_size=8, lr=0.1) converges to the same weights as the closed-form **normal equation**: bias ≈ 6.567, GDP weight ≈ 0.641
- **High learning rate** → fast but noisy convergence
- **Low learning rate** → slow, smooth descent requiring many more epochs
- **SGD (batch=1)** → most noise, erratic curve; **Full batch** → smoothest curve, most expensive per epoch
- Early stopping with `tolerance=5` prevents overfitting and saves unnecessary computation

## How to Run

Open `hw3_solution.ipynb` in [Google Colab](https://colab.research.google.com) or Jupyter and run all cells top to bottom.

**Dependencies** (all available in Colab by default):
```
numpy
pandas
matplotlib
scikit-learn
```

## Concepts Covered

- Linear Regression
- Normal Equation (closed-form solution)
- Batch / Minibatch / Stochastic Gradient Descent
- Feature Standardization
- Train/Test Split
- Learning Curves
- Early Stopping Regularization
- Hyperparameter Tuning
