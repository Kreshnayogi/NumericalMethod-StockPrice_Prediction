# Stock Price Curve Fitting: From-Scratch Linear vs. Quadratic Regression

A numerical methods benchmark implementing **Linear Regression** and **Quadratic Regression** from scratch in NumPy—without high-level ML estimators—to model 38 years of historical Microsoft (`MSFT`) adjusted closing prices (**9,632** trading days, `1986-03-13` to `2024-05-31`). Replacing a first-order line with a second-order Normal Equations polynomial fit increased holdout **R² from 49.7% to 78.1%** and cut testing **MSE by 56.4%** (`3,601.11 → 1,568.58`).

## Regression Fits

| Linear Regression (`R² = 49.7%`) | Quadratic Regression (`R² = 78.1%`) |
| :---: | :---: |
| ![Linear Regression](assets/linear_regression_plot.png) | ![Quadratic Regression](assets/quadratic_regression_plot.png) |

## Approach

- **Feature Mapping & Split:** Converts trading dates to continuous integer ordinals (`pd.Timestamp.toordinal`) to predict `Adj Close`, evaluated on a 70/30 holdout split (`random_state=1`, **6,742** train / **2,890** test rows).
- **Linear OLS Solver:** Computes slope ($m$) and intercept ($c$) for $\hat{y} = mx + c$ directly from closed-form summation formulas:

  ```math
  m = \frac{\sum (x_i - \bar{x})(y_i - \bar{y})}{\sum (x_i - \bar{x})^2}, \quad c = \bar{y} - m\bar{x}
  ```

- **Quadratic Normal Equations Solver:** Constructs the quadratic design matrix $X = [x^2, x, 1]$ and solves for $[a, b, c]^T$ in $\hat{y} = ax^2 + bx + c$ directly via the Normal Equations:

  ```math
  \beta = (X^T X)^{-1} X^T y
  ```

## Results

### Holdout Evaluation (`30%` test split, `n = 2,890`)

| Model | Solver Method | Testing MSE | Testing R² | MSE Change |
| :--- | :--- | :---: | :---: | :---: |
| **Linear Regression** | Closed-form OLS summation | 3,601.11 | 0.4966 (49.7%) | Baseline |
| **Quadratic Regression (Best)** | Normal Equations | **1,568.58** | **0.7807 (78.1%)** | **-56.4%** |

**Key takeaway:** Adding a single quadratic curvature term cuts MSE by more than half across MSFT's long-term compounding trajectory. At the same time, the plots illustrate clear limits of low-degree time-only polynomials: the parabola dips slightly below zero during the flat 1990s–2000s era and underfits the steep post-2016 surge, and evaluating via a random split measures historical curve interpolation rather than forward out-of-time forecasting.

## Tech Stack

`Python 3` · `NumPy` · `Pandas` · `Matplotlib` · `scikit-learn` (`train_test_split` only)

## Quick Start

```bash
pip install numpy pandas matplotlib scikit-learn
```

- **Run the notebook:** Open and run [`NumericalMethodPrediction.ipynb`](NumericalMethodPrediction.ipynb) (loads [`Microsoft Dataset.csv`](Microsoft%20Dataset.csv) directly from the repo root).
- **View slides:** See [`Numerical Method Prediction PPT.pdf`](Numerical%20Method%20Prediction%20PPT.pdf) for the full course presentation.

---

**Author:** Kreshnayogi Dava Berliansyach
