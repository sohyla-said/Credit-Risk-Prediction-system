import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, roc_auc_score, confusion_matrix
import mlflow
import mlflow.sklearn

mlflow.set_experiment("credit_risk_baseline_logreg")

X_train = pd.read_csv("D:/DataScience_projects/Credit_risk/data/X_train.csv")
print(f"X_train loaded successfully: {X_train.shape}")

X_test = pd.read_csv("D:/DataScience_projects/Credit_risk/data/X_test.csv")
print(f"X_test loaded successfully: {X_test.shape}")

y_train = pd.read_csv("D:/DataScience_projects/Credit_risk/data/y_train.csv")
print(f"y_train loaded successfully: {y_train.shape}")

y_test = pd.read_csv("D:/DataScience_projects/Credit_risk/data/y_test.csv")
print(f"y_test loaded successfully: {y_test.shape}")

with mlflow.start_run(run_name="logistic_regression_baseline"):

    # Log model config
    mlflow.log_params({
        "model_type":    "LogisticRegression",
        "class_weight":  "balanced",
        "max_iter":      1000,
        "solver":        "lbfgs",      # sklearn default
        "penalty":       "l2",         # sklearn default
    })

    # Train
    log_reg = LogisticRegression(class_weight='balanced', max_iter=1000)
    log_reg.fit(X_train, y_train)

    # Predict 
    y_pred = log_reg.predict(X_test)
    y_prob = log_reg.predict_proba(X_test)[:, 1]

    # Compute metrics
    auc = roc_auc_score(y_test.values.ravel(), y_prob)

    report = classification_report(y_test, y_pred, output_dict=True)
    f1_default  = report['1']['f1-score']
    precision_1 = report['1']['precision']
    recall_1    = report['1']['recall']

    # Log metrics
    mlflow.log_metrics({
        "test_auc":       auc,
        "f1_default":    f1_default,
        "precision_1":   precision_1,
        "recall_1":      recall_1,
    })

    mlflow.sklearn.log_model(
        log_reg,
        artifact_path="model",
        registered_model_name="credit_risk_baseline"
    )

    # Print output (unchanged)
    print(classification_report(y_test, y_pred))
    print(confusion_matrix(y_test, y_pred))
    print(f"ROC-AUC: {auc:.4f}")


# Classification report:
#                precision    recall  f1-score   support

#            0       0.98      0.82      0.89     20744
#            1       0.22      0.73      0.34      1472

#     accuracy                           0.81     22216
#    macro avg       0.60      0.77      0.62     22216
# weighted avg       0.93      0.81      0.85     22216

# Confusion matrix:
#  [[16966  3778]
#  [  395  1077]]
# ROC-AUC: 0.8516