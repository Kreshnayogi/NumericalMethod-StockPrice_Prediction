# Stock Price Prediction Using Numerical Regression Methods

A numerical methods project implementing and comparing **Linear Regression** and **Quadratic Regression** from first mathematical principles to model and predict Microsoft (MSFT) stock prices. Based on the study *"Numerical Method Prediction"*, this project bypasses black-box machine learning estimators in favor of direct numerical formulations—specifically Ordinary Least Squares summations and the Normal Equations matrix inversion method ($(\mathbf{X}^T \mathbf{X})^{-1} \mathbf{X}^T \mathbf{Y}$)—achieving an **$R^2$ score of 78.07%** and reducing testing **Mean Squared Error (MSE) by 56.4%** with the quadratic model.

---

## 📸 Visual Results & Regression Fits

| Linear Regression Model | Quadratic Regression Model |
| :---: | :---: |
| ![Linear Regression](assets/linear_regression_plot.png) | ![Quadratic Regression](assets/quadratic_regression_plot.png) |
| *Linear fit: underfits long-term non-linear market curvature* | *Quadratic fit: accurately models compounding asset acceleration* |

---

## 🚀 Features & Highlights

* **First-Principles Numerical Solvers:** Formulates and implements both linear slope-intercept solutions and polynomial matrix normal equations from scratch using pure NumPy linear algebra, without relying on high-level machine learning libraries (`sklearn.linear_model`).
* **Temporal Date Transformation:** Converts calendar dates to continuous ordinal timestamps (`pd.Timestamp.toordinal`), mapping discrete chronological points into continuous numerical domain coordinates for regression.
* **Comparative Polynomial Curvature Analysis:**
  * **Linear Baseline:** Highlights the structural limitations of first-degree polynomials when modeling assets with non-linear compounding growth.
  * **Quadratic Improvement:** Demonstrates how second-degree curvature adapts to long-term macroeconomic trends, cutting testing error by more than half.
* **Holdout Validation:** Evaluated on an independent 30% testing split (`random_state=1`), measuring both Mean Squared Error (MSE) and the Coefficient of Determination ($R^2$).

---

## 🛠️ Tech Stack & Dependencies

* **Python 3**
* **NumPy (`numpy`)** — Array stacking (`np.vstack`), matrix dot products (`@`), and matrix inversion (`np.linalg.inv`)
* **Pandas (`pandas`)** — Time series ingestion, datetime parsing, and ordinal date mapping
* **Matplotlib (`matplotlib.pyplot`)** — Visualization of train/test data distributions and fitted regression trajectories
* **Scikit-Learn (`sklearn.model_selection`)** — `train_test_split` for reproducible train/test holdout partitioning

---

## 📂 Project Architecture

```plaintext
NumericalMethod_StockPrice-Prediction/
├── assets/                                      # Regression comparison plots
│   ├── linear_regression_plot.png
│   └── quadratic_regression_plot.png
├── Microsoft Dataset.csv                        # Historical MSFT stock price dataset
├── Numerical Method Prediction PPT.pdf          # Presentation and project slides
├── NumericalMethodPrediction.ipynb              # Primary Jupyter notebook
└── README.md                                    # Project documentation
```

### Mathematical Formulations & Implementation

#### 1. Linear Regression (Ordinary Least Squares)

The linear model assumes a direct relationship $\hat{Y} = mX + c$, where parameters are solved via closed-form summation formulas:

* **Slope ($m$):**
  $$m = \frac{\sum_{i=1}^{n} (X_i - \bar{X})(Y_i - \bar{Y})}{\sum_{i=1}^{n} (X_i - \bar{X})^2}$$
* **Intercept ($c$):**
  $$c = \bar{Y} - m\bar{X}$$
* **Fitted Model:**
  $$\hat{Y} = 0.01531 \cdot X - 11,158.07$$

#### 2. Quadratic Regression (Normal Equations Matrix Solver)

The quadratic model assumes a parabolic relationship $\hat{Y} = aX^2 + bX + c$. Expressing this across $n$ samples in matrix notation:

$$\mathbf{Y} = \mathbf{X}\mathbf{\beta} + \mathbf{\epsilon}$$

Where the design matrix $\mathbf{X}$ and parameter vector $\mathbf{\beta}$ are defined as:

$$\mathbf{X} = \begin{bmatrix} X_1^2 & X_1 & 1 \\ X_2^2 & X_2 & 1 \\ \vdots & \vdots & \vdots \\ X_n^2 & X_n & 1 \end{bmatrix}, \quad \mathbf{\beta} = \begin{bmatrix} a \\ b \\ c \end{bmatrix}$$

Solving for optimal parameters $\mathbf{\beta}$ via the normal equations:

$$\mathbf{\beta} = (\mathbf{X}^T \mathbf{X})^{-1} \mathbf{X}^T \mathbf{Y}$$

* **Fitted Model:**
  $$\hat{Y} = (3.213 \times 10^{-6}) \cdot X^2 - 4.689 \cdot X + 1,710,841.18$$

---

## 📊 Evaluation & Benchmark Results

### Performance Summary (30% Holdout Test Set)

| Model | Equation Type | Testing MSE | Testing $R^2$ Score | Error Reduction |
| :--- | :---: | :---: | :---: | :---: |
| **Linear Regression** | First-Order Polynomial ($\hat{Y} = mX + c$) | 3,601.11 | 0.4966 (49.66%) | Baseline |
| **Quadratic Regression (Best)** | Second-Order Polynomial ($\hat{Y} = aX^2 + bX + c$) | **1,568.58** | **0.7807 (78.07%)** | **56.4% reduction in MSE** |

### Evaluation Metrics

* **Mean Squared Error (MSE):**
  $$\text{MSE} = \frac{1}{n} \sum_{i=1}^{n} (Y_i - \hat{Y}_i)^2$$
* **Coefficient of Determination ($R^2$):**
  $$R^2 = 1 - \frac{\sum_{i=1}^{n} (Y_i - \hat{Y}_i)^2}{\sum_{i=1}^{n} (Y_i - \bar{Y})^2}$$

### Key Insights:
1. **Exponential Trend Modeling:** Microsoft's adjusted closing stock price exhibits significant non-linear growth over time, which a linear straight-line model fundamentally fails to capture ($R^2 \approx 49.7\%$).
2. **Quadratic Fit Superiority:** Introducing a second-degree polynomial term allows the regression curve to adapt to acceleration in stock valuation, increasing explained variance to **78.07%** while drastically lowering prediction error.

---

## 🚀 Getting Started

### Prerequisites

Ensure you have Python 3 installed, then install the dependencies:

```bash
pip install numpy pandas matplotlib scikit-learn
```

### Dataset

The historical dataset is provided locally as [`Microsoft Dataset.csv`](Microsoft%20Dataset.csv) with the following attributes:
* `Date`: Date of trading record
* `Open`, `High`, `Low`, `Close`: Intra-day market metrics
* `Adj Close`: Adjusted closing price (Target $Y$)
* `Volume`: Daily trading volume

### Running the Notebook

1. Navigate to the project directory:
   ```bash
   cd NumericalMethod_StockPrice-Prediction
   ```
2. Launch Jupyter Notebook or VS Code:
   ```bash
   jupyter notebook NumericalMethodPrediction.ipynb
   ```
3. Run all cells to execute the data transformation, solve for regression coefficients, display metrics, and generate the fitted plots.

---

## 👤 Author

* **Kreshnayogi Dava Berliansyach** (22/496686/PA/21352) — Universitas Gadjah Mada (UGM)
