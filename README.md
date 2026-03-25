# 🫁 Lung Cancer Risk Prediction

![Python](https://img.shields.io/badge/Python-3.10-blue?logo=python)
![Scikit-learn](https://img.shields.io/badge/scikit--learn-1.3-orange?logo=scikit-learn)
![Streamlit](https://img.shields.io/badge/Streamlit-App-red?logo=streamlit)
![License](https://img.shields.io/badge/License-MIT-green)

A full machine learning pipeline to predict lung cancer risk level (Low / Medium / High) from patient health attributes — featuring EDA, class imbalance handling, 5-model comparison, hyperparameter tuning, and an interactive Streamlit web app.

---

## 📌 Project Highlights

| Feature | Detail |
|---|---|
| **Dataset** | 1,000 patients, 23 health attributes |
| **Task** | Multi-class classification (Low / Medium / High risk) |
| **Best Model** | Random Forest (hyperparameter-tuned) |
| **Class Imbalance** | Handled via SMOTE oversampling |
| **Deployment** | Interactive Streamlit web app |

---

## 🧪 Methodology

### 1. Exploratory Data Analysis
- Class distribution analysis
- Correlation heatmap across all 23 features
- Feature distributions across risk levels (boxplots, KDE plots)

### 2. Preprocessing
- Dropped non-feature columns (Patient ID)
- Label encoded target variable
- StandardScaler normalization

### 3. Class Imbalance — SMOTE
Applied **SMOTE (Synthetic Minority Oversampling Technique)** on training data only to prevent data leakage and improve minority class recall.

### 4. Multi-Model Comparison

| Model | Accuracy | F1 (Weighted) | CV F1 (5-fold) |
|---|---|---|---|
| Logistic Regression | — | — | — |
| Decision Tree | — | — | — |
| **Random Forest** | **—** | **—** | **—** |
| Gradient Boosting | — | — | — |
| SVM | — | — | — |

> Scores populated after running the notebook.

### 5. Hyperparameter Tuning
GridSearchCV on Random Forest with:
- `n_estimators`: [100, 200]
- `max_depth`: [None, 10, 20]
- `min_samples_split`: [2, 5]

### 6. Feature Importance
Top predictive features identified via Random Forest's built-in feature importances.

---

## 📊 Key Visualizations

| Plot | Description |
|---|---|
| `eda_class_distribution.png` | Bar + pie chart of risk level counts |
| `eda_correlation_heatmap.png` | Feature correlation matrix |
| `eda_feature_distributions.png` | Boxplots: key features × risk level |
| `eda_age_distribution.png` | KDE: age distributions per class |
| `model_comparison.png` | Side-by-side metric comparison bar chart |
| `confusion_matrix_best_model.png` | Confusion matrix of best model |
| `feature_importance.png` | Horizontal bar chart of feature importance |

---

## 🚀 How to Run

### 1. Clone the repository
```bash
git clone https://github.com/Tejasviii474/lung-cancer-risk-prediction
cd lung-cancer-risk-prediction
```

### 2. Install dependencies
```bash
pip install -r requirements.txt
```

### 3. Run the notebook
Open `lung_cancer_ml_upgraded.ipynb` in Jupyter and run all cells.  
This trains the model and saves: `model.pkl`, `scaler.pkl`, `label_encoder.pkl`, `feature_names.pkl`

> **Note:** Model artifacts (`.pkl` files) are **not tracked in Git** — they are listed in `.gitignore` to keep the repo lightweight. You **must** run the notebook to generate them before launching the app.

### 4. Launch the Streamlit app
```bash
streamlit run app.py
```

---

## 🗂️ Project Structure

```
lung-cancer-risk-prediction/
│
├── lung_cancer_ml_upgraded.ipynb   # Full ML pipeline notebook
├── app.py                          # Streamlit web application
├── cancer_patient_data.csv          # Dataset
├── requirements.txt                # Dependencies
├── model.pkl                       # Saved best model (generated)
├── scaler.pkl                      # Fitted scaler (generated)
├── label_encoder.pkl               # Label encoder (generated)
├── feature_names.pkl               # Feature names list (generated)
│
├── eda_class_distribution.png
├── eda_correlation_heatmap.png
├── eda_feature_distributions.png
├── eda_age_distribution.png
├── model_comparison.png
├── confusion_matrix_best_model.png
└── feature_importance.png
```

---

## 🛠️ Tech Stack

- **Python 3.10**
- **Pandas / NumPy** — Data manipulation
- **Scikit-learn** — ML models, preprocessing, evaluation
- **Imbalanced-learn** — SMOTE oversampling
- **Matplotlib / Seaborn** — Visualizations
- **Streamlit** — Web app deployment
- **Joblib** — Model serialization

---

## 📦 Requirements

```
pandas
numpy
scikit-learn
imbalanced-learn
matplotlib
seaborn
streamlit
joblib
```

---

## 📋 Resume Line

> *Built an end-to-end lung cancer risk prediction pipeline (1,000 patients, 23 features) — performed EDA, addressed class imbalance using SMOTE, compared 5 ML models (Logistic Regression, Decision Tree, Random Forest, Gradient Boosting, SVM), tuned hyperparameters via GridSearchCV, and deployed an interactive Streamlit web app.*

---

## ⚠️ Disclaimer

This project is for **educational and portfolio purposes only**. It is not intended for medical diagnosis. Always consult a qualified healthcare professional for medical decisions.

---

## 📄 License

MIT License — see [LICENSE](LICENSE) for details.
