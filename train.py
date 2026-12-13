import pandas as pd
import joblib
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score, GridSearchCV
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score, f1_score

# ---------------------------------------------------------------
# 1. Load the data and clean the column names
# ---------------------------------------------------------------
# The file uses semicolons (;) as separators
df = pd.read_csv("data/data.csv", sep=";")
# Remove hidden spaces/tabs from column names
df.columns = df.columns.str.strip()

# ---------------------------------------------------------------
# 2. Separate features (X) from the target (y)
# ---------------------------------------------------------------
X = df.drop(columns=["Target"])
y = df["Target"]

# ---------------------------------------------------------------
# 3. Train/test split
# ---------------------------------------------------------------
# Split FIRST, before any other step, to avoid data leakage.
# stratify=y keeps the same class proportions in both parts.
# The test set stays untouched until the final evaluation.
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, stratify=y, random_state=42
)
print("Train:", X_train.shape, "Test:", X_test.shape)

# ---------------------------------------------------------------
# 4. Define column types
# ---------------------------------------------------------------
# These columns are stored as numbers but are really categories
# (for example, a course code is a label, not a quantity)
categorical_cols = [
    "Marital status", "Application mode", "Course", "Previous qualification",
    "Nacionality", "Mother's qualification", "Father's qualification",
    "Mother's occupation", "Father's occupation",
]
numeric_cols = [c for c in X.columns if c not in categorical_cols]

# ---------------------------------------------------------------
# 5. Preprocessing
# ---------------------------------------------------------------
# Numeric columns: fill missing values with the median, then scale
numeric_pipe = Pipeline([
    ("imputer", SimpleImputer(strategy="median")),
    ("scaler", StandardScaler()),
])
# Categorical columns: fill missing values with the most frequent value,
# then one-hot encode (handle_unknown="ignore" avoids errors on new categories)
categorical_pipe = Pipeline([
    ("imputer", SimpleImputer(strategy="most_frequent")),
    ("onehot", OneHotEncoder(handle_unknown="ignore")),
])
# ColumnTransformer applies each pipeline to its own columns
preprocess = ColumnTransformer([
    ("num", numeric_pipe, numeric_cols),
    ("cat", categorical_pipe, categorical_cols),
])

# ---------------------------------------------------------------
# 6. Full pipelines: preprocessing + model
# ---------------------------------------------------------------
# class_weight="balanced" stops the model from ignoring the smaller classes
rf_pipe = Pipeline([
    ("prep", preprocess),
    ("model", RandomForestClassifier(random_state=42, class_weight="balanced")),
])
lr_pipe = Pipeline([
    ("prep", preprocess),
    ("model", LogisticRegression(max_iter=2000, class_weight="balanced")),
])

# ---------------------------------------------------------------
# 7. Baseline comparison with 5-fold cross-validation
# ---------------------------------------------------------------
# Uses the training data only. Macro F1 treats all three classes equally.
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
for name, pipe in [("Random Forest", rf_pipe), ("Logistic Regression", lr_pipe)]:
    scores = cross_val_score(pipe, X_train, y_train, cv=cv, scoring="f1_macro")
    print(f"{name}: macro F1 = {scores.mean():.3f} (+/- {scores.std():.3f})")

# ---------------------------------------------------------------
# 8. Hyperparameter search with GridSearchCV (training data only)
# ---------------------------------------------------------------
# The "model__" prefix tells the pipeline which step the setting belongs to
param_grid = {
    "model__n_estimators": [200, 400],
    "model__max_depth": [None, 10, 20],
    "model__min_samples_leaf": [1, 3],
}
grid = GridSearchCV(
    rf_pipe, param_grid, cv=cv, scoring="f1_macro", n_jobs=-1, verbose=1
)
grid.fit(X_train, y_train)

print("\nBest settings:", grid.best_params_)
print(f"Best CV macro F1: {grid.best_score_:.3f}")

# ---------------------------------------------------------------
# 9. Final evaluation on the held-out test set (run ONLY ONCE)
# ---------------------------------------------------------------
# Do not change settings after looking at these results,
# otherwise the test set is no longer a fair exam.
best_model = grid.best_estimator_
y_pred = best_model.predict(X_test)

print("\nTest accuracy:", round(accuracy_score(y_test, y_pred), 3))
print("Test macro F1:", round(f1_score(y_test, y_pred, average="macro"), 3))
print("\n", classification_report(y_test, y_pred))

labels = ["Dropout", "Enrolled", "Graduate"]
print("Confusion matrix (rows = actual, columns = predicted):")
print(pd.DataFrame(confusion_matrix(y_test, y_pred, labels=labels),
                   index=labels, columns=labels))

# ---------------------------------------------------------------
# 10. Save the trained pipeline (the Streamlit app will load this file)
# ---------------------------------------------------------------
joblib.dump(best_model, "dropout_pipeline.joblib")
print("\nModel saved: dropout_pipeline.joblib")

# ---------------------------------------------------------------
# 11. Save the results for the dashboard (metrics.json)
# ---------------------------------------------------------------
import json

report = classification_report(y_test, y_pred, output_dict=True)
cm = confusion_matrix(y_test, y_pred, labels=labels)

# Feature importance: add up the one-hot columns so that every original
# column gets a single score
prep = best_model.named_steps["prep"]
rf = best_model.named_steps["model"]
importance = {}
for feat_name, score in zip(prep.get_feature_names_out(), rf.feature_importances_):
    clean = feat_name.split("__", 1)[1]
    for col in categorical_cols:
        if clean.startswith(col + "_"):
            clean = col
            break
    importance[clean] = importance.get(clean, 0) + float(score)
top_features = dict(sorted(importance.items(), key=lambda kv: kv[1], reverse=True)[:8])

metrics = {
    "accuracy": round(accuracy_score(y_test, y_pred), 3),
    "macro_f1": round(f1_score(y_test, y_pred, average="macro"), 3),
    "dropout_recall": round(report["Dropout"]["recall"], 3),
    "test_size": int(len(y_test)),
    "labels": labels,
    "confusion_matrix": cm.tolist(),
    "top_features": top_features,
}
with open("metrics.json", "w") as f:
    json.dump(metrics, f, indent=2)
print("Dashboard metrics saved: metrics.json")