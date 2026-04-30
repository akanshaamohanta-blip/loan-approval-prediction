# Loan Approval Prediction

A machine learning project that predicts whether a loan application will be **approved or rejected**,  
based on applicant details like income, credit history, education, and loan amount.

## How It Works

1. Load the loan dataset (614 records)
2. Explore data and identify missing values
3. Fill missing values (mode for categorical, median for numerical)
4. Label-encode categorical features
5. Split into 80% train / 20% test sets
6. Scale features using StandardScaler
7. Train three models: Logistic Regression, Decision Tree, Random Forest
8. Evaluate using Accuracy, Precision, Recall, F1, and Confusion Matrix
9. Predict approval for a new applicant

## Project Structure

```
loan-approval-prediction/
│
├── loan_approval.py          # Main Python script
├── loan.csv                  # Dataset (download separately – see below)
├── confusion_matrices.png    # Auto-generated after running the script
├── requirements.txt          # Python dependencies
└── README.md
```
## Dataset

Download the Loan Prediction Dataset from Kaggle:  
🔗 https://www.kaggle.com/datasets/altruistdelhite04/loan-prediction-problem-dataset

Place `train.csv` and rename it to `loan.csv` in this folder.

**Features:**

| Feature | Description |
|---------|-------------|
| Gender | Male / Female |
| Married | Applicant married (Y/N) |
| Dependents | Number of dependents |
| Education | Graduate / Not Graduate |
| Self_Employed | Self employed (Y/N) |
| ApplicantIncome | Applicant income |
| CoapplicantIncome | Co-applicant income |
| LoanAmount | Loan amount (thousands) |
| Loan_Amount_Term | Term in months |
| Credit_History | 1 = good, 0 = bad |
| Property_Area | Urban / Semiurban / Rural |
| Loan_Status | Y = Approved, N = Rejected |

## Setup & Run

```bash
# 1. Clone the repo
git clone https://github.com/YOUR_USERNAME/loan-approval-prediction.git
cd loan-approval-prediction

# 2. Install dependencies
pip install -r requirements.txt

# 3. Add dataset (loan.csv) to this folder

# 4. Run the script
python loan_approval.py
```

## Sample Results

| Model | Accuracy | Precision | Recall | F1 Score |
|-------|----------|-----------|--------|---------|
| Logistic Regression | ~80% | ~0.82 | ~0.93 | ~0.87 |
| Decision Tree | ~77% | ~0.80 | ~0.91 | ~0.85 |
| Random Forest | ~82% | ~0.84 | ~0.93 | ~0.88 |

## Tech Stack

| Tool | Purpose |
|------|---------|
| Python | Core language |
| Pandas / NumPy | Data loading and cleaning |
| Scikit-learn | Models, encoding, metrics |
| Matplotlib | Confusion matrix visualization |

## Author

**Akanshaa Mohanta**  
[LinkedIn](https://linkedin.com/in/akanshaamohanta) • [GitHub](https://github.com/akanshaamohanta-blip)
