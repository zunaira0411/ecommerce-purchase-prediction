# E-Commerce Purchase Prediction (Machine Learning Workflow)

## Project Overview
This project analyzes an e-commerce session dataset (`Ecommerce.csv` — 25,000 sessions across 29 features) and implements a supervised **Machine Learning** classification pipeline to predict whether a user session results in a completed purchase (`purchased`: `1` = Yes, `0` = No).

Aligned with **AI Analyst Syllabus — Unit III: Machine Learning and Deep Learning**, this solution demonstrates the complete end-to-end Machine Learning Workflow: data inspection, cleaning, leakage prevention, correlation analysis, categorical encoding, stratified train/test splitting, model training, and performance evaluation.

---

## Why Machine Learning (Random Forest) Over Deep Learning?
- **Structured Tabular Data:** `Ecommerce.csv` consists of 25,000 structured records combining numerical metrics (`unit_price`, `time_on_site_sec`, `pages_viewed`) and categorical attributes (`device_type`, `marketing_channel`, `product_category`). Tree-based ensemble algorithms handle mixed tabular data natively and capture non-linear conversion rules (e.g., `added_to_cart == 1` interacting with session duration and user type) more reliably than standard neural networks.
- **Workflow Interpretability & Efficiency:** Random Forest follows the standard `scikit-learn` ML pipeline, trains rapidly on CPU without GPU overhead, and supports class-imbalance weighting (`class_weight="balanced"`).

---

## Repository Structure
```text
ecommerce-purchase-prediction/
├── Ecommerce.csv                  # Dataset (25,000 rows × 29 columns)
├── Ecommerce_ML_Analysis.ipynb    # Complete Google Colab / Jupyter Notebook
├── requirements.txt               # Required Python libraries
└── README.md                      # Project documentation and evaluation summary
```

---

## Methodology & Machine Learning Workflow

### 1. Data Cleaning & Leakage Prevention
- **Missing Values & Duplicates:** Verified `0` missing values and removed any duplicate records using `drop_duplicates()`.
- **Post-Purchase Data Leakage Removal:** Dropped identifier columns (`customer_id`, `session_id`, `visit_date`) and post-outcome variables (`revenue`, `revenue_normalized`, `cart_abandoned`, `rating`, `review_text`, `review_helpful_votes`) that are only recorded after a transaction occurs.

### 2. Correlation Analysis
- Computed a pairwise Pearson correlation matrix and visualized it via a Seaborn heatmap.
- Removed `session_duration_bucket` due to high multicollinearity ($r = 0.968$) with `time_on_site_sec`.

### 3. Categorical Encoding & Feature Scaling
- **One-Hot Encoding:** Applied `OneHotEncoder(drop="first")` to nominal categorical features (`device_type`, `marketing_channel`, `product_category`, `payment_method`, `visit_season`).
- **Standard Scaling:** Applied `StandardScaler` to continuous and discrete numerical features.

### 4. Data Splitting
- Performed a stratified **80% / 20% train-test split** (`20,000` training samples, `5,000` testing samples), preserving the class distribution (`22.46%` purchases vs. `77.54%` non-purchases).

### 5. Model Training & Evaluation
Trained a balanced **Random Forest Classifier** (`n_estimators=150`, `max_depth=12`, `class_weight="balanced"`, `random_state=42`).

#### Test Set Performance ($n = 5,000$)
| Metric | Score |
| :--- | :---: |
| **Accuracy** | `0.6410` (64.10%) |
| **Precision** | `0.3644` (36.44%) |
| **Recall** | `0.8041` (80.41%) |
| **F1-Score** | `0.5015` |
| **ROC-AUC** | `0.7542` |

- **Results Analysis:** With class balancing enabled, the model achieves **80.41% Recall** (identifying 903 out of 1,123 actual buyers in the test set) and a **0.7542 ROC-AUC** score, making it well suited for targeted e-commerce conversion campaigns where capturing high-intent shoppers is prioritized.

---

## How to Run
1. Clone the repository or download the files:
   ```bash
   git clone https://github.com/<your-username>/ecommerce-purchase-prediction.git
   cd ecommerce-purchase-prediction
   ```
2. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```
3. Open `Ecommerce_ML_Analysis.ipynb` in **Google Colab** or **Jupyter Notebook**, ensure `Ecommerce.csv` is in the working directory, and run all cells.
