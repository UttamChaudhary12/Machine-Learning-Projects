# Credit risk classification

[credit_score.ipynb](credit_score.ipynb) classifies monthly credit records as high or lower risk. The high-risk class consists of records with a delinquency status of `2`, `3`, `4`, or `5`, corresponding to at least 60 days overdue.

## Data

| File | Role |
| --- | --- |
| [application_record.csv](../data/application_record.csv) | Applicant profile and employment information |
| [credit_record.csv](../data/credit_record.csv) | Monthly credit history with delinquency status |
| [final_credit_data.csv](../data/final_credit_data.csv) | The 777,715-row join on customer `ID`. Running the notebook rewrites this CSV from the two source files. |

## Run the notebook

From the repository root, install the dependencies in a Python 3.12 or 3.13 environment and launch Jupyter. The pandas version range preserves the `object` dtype that the notebook uses to identify categorical predictors.

```bash
python -m pip install jupyterlab numpy "pandas>=2.2,<3" matplotlib seaborn scikit-learn joblib
python -m jupyterlab CreditScore/credit_score.ipynb
```

The notebook reads and writes `data/...` relative to the kernel's working directory. If the kernel starts inside `CreditScore`, run `%cd ..` in a new first cell before running the notebook from top to bottom. The grouped grid search fits multiple models and can take time to finish.

## Method and results

The notebook engineers age, employment, and record-age features and keeps all records from each customer together in the train/test split and cross-validation folds. It fits imputation, scaling, and encoding inside the model pipelines. It compares logistic regression, a decision tree, random forest, and AdaBoost, then tunes the decision tree and random forest using grouped cross-validation and high-risk F1.

| Tuned Random Forest metric | Saved test result |
| --- | ---: |
| Accuracy | 99.12% |
| Balanced accuracy | 58.24% |
| High-risk precision | 6.77% |
| High-risk recall | 17.14% |
| High-risk F1 | 0.0971 |

Only 426 of 154,443 test records were high risk, and the model missed about 83% of those cases. The notebook compares the model with a majority-class baseline and includes a precision-recall curve, a confusion matrix, feature importance, and exploratory error-rate comparisons by gender and age group. These results support exploratory analysis of monthly records. Automated lending decisions would require further validation.
