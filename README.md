# Student Dropout Early Warning System

A scikit-learn machine learning pipeline that estimates which university students are at risk of dropping out after the second semester, so advisors can offer support in time. The model only flags students; a human advisor makes the final decision.

**Live app:** https://kishwar-dropout-warning.streamlit.app

## Problem

Many students leave university before finishing their degree. This hurts the student's future and costs the institution revenue, and it is usually noticed only after the student has left. This project predicts the outcome (Dropout, Enrolled or Graduate) from academic, financial and demographic data.

## Data

UCI Machine Learning Repository, "Predict Students' Dropout and Academic Success" (4,424 students, 36 features, 3 classes). Class distribution: Graduate 50%, Dropout 32%, Enrolled 18%.

## Method

1. Stratified 80/20 train/test split, done before any other step to avoid data leakage.
2. `ColumnTransformer` with separate preprocessing for numeric columns (median imputation, scaling) and categorical columns (most-frequent imputation, one-hot encoding).
3. Full `Pipeline` combining preprocessing and a Random Forest classifier, compared with Logistic Regression (5-fold cross-validated macro F1: 0.720 vs 0.709).
4. `GridSearchCV` (5-fold, macro F1) over `n_estimators`, `max_depth` and `min_samples_leaf`. Best settings: 400 trees, `max_depth=20`, `min_samples_leaf=1`.
5. One final evaluation on the held-out test set.

## Results (held-out test set, 885 students)

| Metric | Value |
|---|---|
| Accuracy | 0.762 |
| Macro F1 | 0.713 |
| Dropout recall | 0.70 |
| Enrolled recall | 0.58 |
| Graduate recall | 0.87 |

The Enrolled class is the hardest to predict because it sits between Dropout and Graduate. Accuracy alone is not enough here because the classes are imbalanced, so macro F1 and per-class recall are reported.

## Dashboard features

- Student form with class probabilities and a risk level (low, medium, high)
- Adjustable risk threshold
- "Why this result": what-if test showing which improvements would lower this student's risk the most, with suggested support
- Model performance: metrics, feature importance and confusion matrix
- Business impact estimate based on the user's own assumptions

## Run locally

```
pip install -r requirements.txt
python train.py
python -m streamlit run app.py
```

## Project structure

- `train.py`: preprocessing, pipeline, GridSearchCV, evaluation, saves the model and `metrics.json`
- `app.py`: Streamlit dashboard
- `explore.py`: quick look at the data
- `data/data.csv`: dataset
- `dropout_pipeline.joblib`: trained pipeline
- `metrics.json`: test results shown in the dashboard

## Limitations and responsible use

- The data comes from a Portuguese institution. It would need to be retrained on local data before real use in Pakistan.
- The app form uses 11 inputs; the remaining columns are filled with typical values from the training data.
- Feature importance shows what the model relied on, not the real cause of dropout. Columns with many categories (such as parents' occupation) tend to get higher importance in Random Forests.
- The "Why this result" section is a what-if estimate from the model, not a guarantee.
- The model will sometimes miss at-risk students and sometimes flag students who are fine.
- Sensitive columns (gender, nationality, marital status) are part of the training data. Testing the model without them is a possible next step.
- The business impact numbers are example assumptions, not real institution data.

## Data citation

Realinho, V., Vieira Martins, M., Machado, J., & Baptista, L. (2021). *Predict Students' Dropout and Academic Success* [Dataset]. UCI Machine Learning Repository. https://doi.org/10.24432/C5MC89