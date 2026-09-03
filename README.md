# Practical Application III: Comparing Classifiers

This project compares K-Nearest Neighbors, Logistic Regression, Decision Trees, and
Support Vector Machines for predicting whether a bank client will subscribe to a
term deposit.

**[Open the complete Jupyter Notebook](prompt_III.ipynb)**

## Summary of findings

The raw dataset contains 41,188 contacts and 20 input features. After removing 12
duplicate rows, the analysis uses 41,176 contacts. Only 11.3% of these contacts
subscribed, so a model that predicts "no" for everyone is already 88.7% accurate. For
that reason, model selection uses ROC-AUC rather than accuracy. ROC-AUC measures how
well a model ranks subscribers above non-subscribers across classification thresholds.

The tuned SVM has the best 3-fold cross-validated ROC-AUC (0.6537) and a test ROC-AUC
of 0.6621. This is an improvement over its default test ROC-AUC of 0.5797, but it is
still only modest predictive performance. The bank should use model scores to
prioritize calls and choose a classification threshold based on campaign capacity,
not use the model to automatically exclude clients.

## Model results

All models use the same bank-client features, stratified train/test split, preprocessing
pipeline, and ROC-AUC scoring. `GridSearchCV` tunes regularization and class weight for
Logistic Regression, neighbor count for KNN, depth and class weight for the Decision
Tree, and regularization and class weight for the SVM.

| Model | CV ROC-AUC | Test ROC-AUC | Test Accuracy | Recall | Precision |
|---|---:|---:|---:|---:|---:|
| **SVM (RBF)** | **0.6537** | **0.6621** | 0.6058 | 0.6293 | 0.1675 |
| Logistic Regression | 0.6478 | 0.6510 | 0.5874 | 0.6347 | 0.1615 |
| Decision Tree | 0.6430 | 0.6537 | 0.8866 | 0.0183 | 0.4250 |
| KNN | 0.6384 | 0.6416 | 0.8877 | 0.0226 | 0.5385 |

The accuracy/recall contrast is important. KNN and the Decision Tree are about 89%
accurate but identify only about 2% of subscribers. The balanced SVM and Logistic
Regression identify about 63% of subscribers, although their precision is low. This
demonstrates why accuracy alone is not appropriate for this imbalanced target.

The Logistic Regression coefficients provide a simpler interpretation of the client
features. Student and retired job categories have the strongest positive associations
with predicted subscription, while unknown credit default status and blue-collar work
have negative associations. These are predictive associations, not causal effects.

## Exploratory analysis

The notebook uses pandas for data cleaning and summary tables and seaborn/matplotlib
for readable plots of categorical and continuous variables. Key observations include:

- Age distributions overlap substantially across outcomes, so age alone offers limited
  predictive separation.
- Subscription rates differ across job categories, with students and retired clients
  above the overall average.
- A chi-square test finds an association between job and subscription
  (χ² = 961.74, p < 0.001), but Cramér's V = 0.153 indicates that the association is
  modest rather than strong.
- `duration` is excluded from modeling because call duration is unknown before a call
  and would leak information unavailable when prioritizing clients.

## Project structure

```text
module17-bank-marketing/
|-- README.md                        project summary and reproducibility instructions
|-- prompt_III.ipynb                 complete analysis
|-- CRISP-DM-BANK.pdf                accompanying research paper
`-- data/
    |-- bank-additional-full.csv     dataset used by the notebook
    |-- bank-additional.csv          UCI-provided 10% sample
    `-- bank-additional-names.txt    UCI data dictionary
```

## Running the notebook

```bash
python3 -m venv .venv
.venv/bin/pip install pandas numpy scipy scikit-learn seaborn matplotlib jupyter
.venv/bin/jupyter nbconvert --to notebook --execute --inplace \
  --ExecutePreprocessor.timeout=1800 prompt_III.ipynb
```