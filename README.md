# Machine Learning Project

Three complete machine learning projects across three difficulty levels.

## 📁 Projects

### 🎮 Fun Project — Tic-Tac-Toe
A two-player Tic-Tac-Toe game on a 3×3 board, with win/draw/valid-move detection.

**File:** [`Fun_Project/tic_tac_toe.py`](Fun_Project/tic_tac_toe.py)

**Run:**
```bash
python Fun_Project/tic_tac_toe.py
```

**Concepts:** loops, conditional logic, 2D matrix (board), game-state checking.

---

### 📈 Intermediate — House Price Prediction (Regression)
Predict California house prices from 8 features (rooms, location, income, etc.).

**File:** [`Intermediate/house_price_prediction.py`](Intermediate/house_price_prediction.py)

**Run:**
```bash
python Intermediate/house_price_prediction.py
```

**Models:** Linear Regression, Decision Tree Regressor
**Libraries:** scikit-learn, pandas, numpy
**Metrics:** MSE, RMSE, MAE

*Sample result (20,640 samples):*

| Model | RMSE |
|---|---|
| Linear Regression | 0.7456 |
| Decision Tree | 0.6442 |

---

### 🏥 Advance — Early Disease Detection (Classification)
Detect breast cancer (malignant vs benign) from 30 cell features.

**File:** [`Advance/early_disease_detection.py`](Advance/early_disease_detection.py)

**Run:**
```bash
python Advance/early_disease_detection.py
```

**Models:** Logistic Regression, Decision Tree
**Libraries:** scikit-learn, numpy
**Metrics:** accuracy, precision, recall, F1-score, ROC-AUC

*Sample result (569 samples):*

| Model | Accuracy | ROC-AUC |
|---|---|---|
| Logistic Regression | 98.25% | 0.9954 |
| Decision Tree | 92.11% | 0.9163 |

---

## 🛠️ Setup

```bash
pip install scikit-learn pandas numpy
```

Both ML projects use built-in datasets (no manual download required).

## 📜 License

This project is for educational purposes.
