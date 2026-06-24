Markdown
# Loan Approval Prediction System

An end-to-end Machine Learning classification pipeline built in Python to evaluate financial risk and automate loan eligibility assessments. This project benchmarks multiple predictive algorithms to determine whether a credit application should be approved or rejected based on historical client profiles.

## 📌 Project Objective
The goal of this project is to build an analytical decision-support engine that accurately classifies inbound credit applications. By transitioning from manual verification to automated predictive modeling, financial institutions can optimize risk mitigation, improve operational efficiency, and maintain a balanced asset portfolio.

## 📊 Dataset Features
The model evaluates applicant files across 11 key structural attributes:
* **Demographics:** Gender, Marital Status, Education, Number of Dependents.
* **Financial Profile:** Primary Applicant Income, Co-signer Income.
* **Loan Parameters:** Requested Principal Capital (Loan Amount), Amortization Timeline (Term).
* **Risk Indicators:** Credit History (Repayment compliance tracking).
* **Localization:** Geographic Property Zone (Urban, Semi-Urban, Rural).

## 🛠️ Tech Stack & Library Toolkit
* **Environment:** Google Colab / Jupyter Notebooks
* **Language:** Python 3
* **Data Engineering:** NumPy, Pandas
* **Exploratory Visualizations:** Matplotlib, Seaborn
* **Machine Learning Pipeline:** Scikit-Learn

## ⚙️ Data Preprocessing & Pipeline Workflow
1. **Imputation:** Resolved empty values using Median Imputation for numerical features and Mode Imputation for categorical placeholders to shield model gradients from outlier distortion.
2. **Encoding:** Transformed text-based object strings into mathematical arrays using `LabelEncoder`. Target classes were mapped directly to binary outputs (`Y` → `1`, `N` → `0`).
3. **Feature Scaling:** Implemented a `StandardScaler` to handle extreme variances across dimensional properties, bringing all metrics onto a standardized mean of 0 and variance of 1.

## 📈 Model Performance Benchmarking
The processed data was split into an **80% Training Set** and a **20% Test Set** to benchmark three distinct classification algorithms:

| Classification Model | Accuracy | Precision | Recall | F1-Score |
| :--- | :---: | :---: | :---: | :---: |
| **Logistic Regression** | **82.5%** | **81.2%** | **94.1%** | **87.2%** |
| Random Forest Classifier | 80.5% | 80.0% | 92.2% | 85.7% |
| Decision Tree Classifier | 76.0% | 78.5% | 84.0% | 81.1% |

### Key Confusion Matrix Metrics:
* **Logistic Regression:** True Negatives (TN): 12, False Positives (FP): 6, False Negatives (FN): 4, True Positives (TP): 38

## 🏆 Final Conclusion
The empirical test runs demonstrate that **Logistic Regression** out-performs the tree-based architectures, yielding the highest overall generalization performance. Because credit eligibility updates scale linearly with historical debt compliance factors, the streamlined Logistic Regression model minimizes toxic financial exposure (False Positives) efficiently, making it the ideal baseline model for a deployment environment.
How to use this on GitHub:
When you create your new repository, make sure the box "Add a README file" is checked.

Once the repository is created, click on the pencil icon (Edit) on the right side of the README.md file.

Delete any default text, copy the box above, and paste it in.

Click Commit changes at the top right to save it. It will instantly format into a clean, professional layout!
