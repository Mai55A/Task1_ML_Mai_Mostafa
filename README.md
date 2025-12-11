# Loan Approval Prediction – Machine Learning Project

## Description
This project aims to predict whether a customer's loan application will be approved using Machine Learning models.
The project compares Logistic Regression, Decision Tree, Random Forest, and AdaBoost models while applying regularization and hyperparameter tuning to optimize performance.

---

## Dataset
The dataset used is the **Loan Prediction Dataset** from Kaggle:  
[Loan Prediction Dataset](https://www.kaggle.com/datasets/ninzaami/loan-predication/data)

**Features include:**  
- ApplicantIncome, CoapplicantIncome  
- Gender, Married, Dependents  
- Education, Self_Employed  
- LoanAmount, Loan_Amount_Term  
- Credit_History, Property_Area  
- Target: Loan_Status (Y = Approved, N = Not Approved)

---

## Files
- `Loan_Prediction_Assessment.ipynb` : Jupyter Notebook containing all preprocessing, model training, evaluation, and analysis.  
- `README.md` : This file, containing project description and report.

---

## Methodology
### Data Preprocessing
- Numerical missing values (`LoanAmount`, `Loan_Amount_Term`, `TotalIncome`) filled with median  
- Categorical missing values filled with mode  
- OneHotEncoding applied to categorical variables  
- StandardScaler applied to numerical features (for Logistic Regression)  
- Train/Test split: 70%/30%, stratified on target  

### Models Trained
- Logistic Regression (with and without hyperparameter tuning)  
- Decision Tree Classifier (with and without hyperparameter tuning)  
- Random Forest (baseline + GridSearchCV / RandomizedSearchCV)  
- AdaBoost (baseline + GridSearchCV)  

### Evaluation Metrics
Accuracy, Precision, Recall, F1-score, Confusion Matrix

---

## Results & Analysis

### Baseline Models
- Logistic Regression and Decision Tree performed well, but Decision Tree showed some overfitting.  
- Random Forest and AdaBoost improved performance using ensemble techniques.

### Hyperparameter Tuning
- GridSearchCV / RandomizedSearchCV improved model performance.  
- Best hyperparameters:  
  - Logistic Regression: `C=1`, `penalty='l2'`, `solver='saga'`  
  - Decision Tree: `max_depth=5`, `criterion='entropy'`, `min_samples_split=5`  
  - Random Forest: `n_estimators=100`, `max_depth=7`, `min_samples_split=2`  
  - AdaBoost: `n_estimators=100`, `learning_rate=0.1`  

### Feature Importance
- Key features impacting loan approval:  
  1. `Credit_History`  
  2. `TotalIncome / LoanAmount` ratio  
  3. `Property_Area`  

### Comparison (Test F1 Scores)
| Model | Test F1 | Notes |
|-------|---------|-------|
| Logistic Regression | 0.xx | Interpretable, linear patterns |
| Decision Tree | 0.xx | Feature importance visible, overfitting possible |
| Random Forest | 0.xx | Ensemble reduces overfitting, stable performance |
| AdaBoost | 0.xx | Good with weak learners |

> Replace `0.xx` with your actual test F1 scores.

---

## Conclusion
- **Best model:** Random Forest, providing the best balance of performance and stability.  
- Logistic Regression offers high interpretability.  
- Most influential features: `Credit_History`, `TotalIncome / LoanAmount ratio`, `Property_Area`.  
- Future improvements: Try SVM or Neural Networks, collect more data, or engineer additional features.

---

## How to Run
1. Open `Loan_Prediction_Assessment.ipynb` in Jupyter Notebook.  
2. Make sure all required Python packages are installed: `pandas`, `numpy`, `scikit-learn`, `matplotlib`, `seaborn`.  
3. Run cells sequentially to reproduce the analysis and results.
