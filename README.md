# 📊 Bank Deposit Classification Project

This project is based on the notebook `Project_4_ML.ipynb` and demonstrates a full machine learning workflow for predicting whether a bank client will make a deposit.

## 🚀 Project overview

- Load and clean a banking dataset from `data/bank_fin.csv`
- Handle missing values and outliers
- Perform exploratory data analysis (EDA)
- Transform categorical features and prepare the dataset for modeling
- Train and evaluate multiple classification models
- Compare performance of baseline, tuned, and ensemble models

## 🧹 Data preprocessing

- Converted `balance` to numeric values and filled missing values with the median
- Replaced `unknown` values in `job` and `education` with the mode
- Removed `balance` outliers using interquartile range (IQR) filtering
- Encoded binary columns `default`, `housing`, `loan`, and `deposit` as 0/1
- One-hot encoded categorical columns: `job`, `marital`, `contact`, `month`, `poutcome`
- Used `LabelEncoder` for `education`

## 📈 Exploratory data analysis

- Visualized the target variable distribution and class balance
- Computed summary statistics for numeric features
- Generated pairplots and correlation heatmaps
- Analyzed categorical distributions by deposit status
- Compared customer segments such as age groups, education, and marital status

## 🔧 Feature selection and scaling

- Prepared feature matrix `X` and target vector `y`
- Split the data with `train_test_split` using stratified sampling
- Selected the top 15 features with `SelectKBest(f_classif)`
- Scaled features with `MinMaxScaler`

## 🧠 Models trained

- Logistic Regression
- Decision Tree
- Random Forest
- Gradient Boosting
- Stacking ensemble combining logistic regression, decision tree, and gradient boosting

## ⚙️ Hyperparameter tuning

- Performed `GridSearchCV` for the decision tree
- Used `Optuna` to tune the random forest classifier

## ✅ Results

- Printed classification reports for all models
- Compared model performance on the test set
- Visualized feature importances from the gradient boosting classifier

## 📁 Files

- `Project_4_ML.ipynb` — main notebook with the complete analysis
- `data/bank_fin.csv` — source dataset used for training and evaluation

## 📝 Notes

- The notebook uses `sklearn` for modeling and `seaborn`/`matplotlib` for visualization
- The project workflow covers data cleaning, EDA, transformation, model training, and tuning
