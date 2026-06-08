import pandas as pd
import xgboost as xgb
import optuna
from sklearn.metrics import (
    classification_report, 
    roc_auc_score, 
    confusion_matrix, 
    f1_score,
    )
import numpy as np
import shap
import mlflow
import mlflow.xgboost
import os

mlflow.set_experiment("credit_risk_xgboost1")

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))



def run_training(
    data_dir: str   = None,
    models_dir: str = None,
    n_trials: int   = 50,
    experiment_name: str = "credit_risk_xgboost",
):
    data_dir   = data_dir   or os.path.join(BASE_DIR, "data")
    models_dir = models_dir or os.path.join(BASE_DIR, "models")

    # ── Load data ─────────────────────────────────────────────────────────────
    X_train = pd.read_csv(os.path.join(data_dir, "X_train_raw.csv"))
    X_val   = pd.read_csv(os.path.join(data_dir, "X_val_raw.csv"))
    X_test  = pd.read_csv(os.path.join(data_dir, "X_test_raw.csv"))
    y_train = pd.read_csv(os.path.join(data_dir, "y_train_raw.csv")).squeeze()
    y_val   = pd.read_csv(os.path.join(data_dir, "y_val.csv")).squeeze()
    y_test  = pd.read_csv(os.path.join(data_dir, "y_test.csv")).squeeze()

    mlflow.set_experiment(experiment_name)

    # ── Optuna objective ──────────────────────────────────────────────────────
    # function to define 1 experiment
    # it must return a single number - the score to optimize    
    def objective(trial):
        params = {
            'n_estimators':      trial.suggest_int('n_estimators', 500, 5000),
            'max_depth':         trial.suggest_int('max_depth', 3, 12),
            'learning_rate':     trial.suggest_float('learning_rate', 0.01, 0.2, log=True),
            'subsample':         trial.suggest_float('subsample', 0.6, 1.0),    # Fraction of training rows randomly sampled to build each tree.
            'colsample_bytree':  trial.suggest_float('colsample_bytree', 0.6, 1.0),  # Fraction of features randomly sampled per tree
            'min_child_weight':  trial.suggest_int('min_child_weight', 1, 10),
            'gamma':             trial.suggest_float('gamma', 1e-5, 0.1, log=True),
            # regularization penalties that shrink the tree weights to prevent overfitting
            'reg_alpha':         trial.suggest_float('reg_alpha', 1e-5, 1.0, log=True),
            'reg_lambda':        trial.suggest_float('reg_lambda', 0.5, 5.0, log=True),
            'scale_pos_weight':  trial.suggest_float('scale_pos_weight', 10, 30),
        }
        with mlflow.start_run(nested=True, run_name=f"trial_{trial.number}"):
            mlflow.log_params(params)

            model = xgb.XGBClassifier( **params, eval_metric='auc', random_state=42, early_stopping_rounds=200)
            
            model.fit(X_train, y_train, eval_set=[(X_val, y_val)], verbose=False)
            
            trial.set_user_attr('best_iteration', model.best_iteration)

            auc = roc_auc_score(y_val.values.ravel(), model.predict_proba(X_val)[:, -1])
            
            mlflow.log_metric("val_auc", auc)

        return auc

    # ── Run study ─────────────────────────────────────────────────────────────
    # Creates a study — Optuna's container for all trials and results
    # direction='maximize' tells it you want the highest AUC possible.
    study = optuna.create_study(direction='maximize')
    # Runs the objective function n_trials times
    study.optimize(objective, n_trials=n_trials)

    best_params = study.best_params
    best_params['n_estimators'] = study.best_trial.user_attrs['best_iteration'] + 1

    # ── Final model ───────────────────────────────────────────────────────────
    with mlflow.start_run(run_name='final_model'):
        # log best params
        mlflow.log_params(best_params)
        mlflow.log_metric("best_optuna_val_auc", study.best_value)

        best_model = xgb.XGBClassifier(**best_params, eval_metric='auc', random_state=42)
        best_model.fit(X_train, y_train, verbose=50)

        # Threshold on validation set
        val_prob  = best_model.predict_proba(X_val)[:, 1]
        threshold = _get_threshold(y_val, val_prob)
        mlflow.log_metric("decision_threshold", threshold)

        # Evaluate on test set
        test_prob = best_model.predict_proba(X_test)[:, 1]
        y_pred    = (test_prob >= threshold).astype(int)

        # log test metrics
        mlflow.log_metric("test_auc", roc_auc_score(y_test, test_prob))
        mlflow.log_metric("test_f1",  f1_score(y_test, y_pred))

        # log and register the model
        mlflow.xgboost.log_model(
            best_model,
            artifact_path='model',
            registered_model_name="credit_risk_xgboost",
        )

    print(f"AUC-ROC:  {roc_auc_score(y_test, test_prob):.4f}")
    print(f"F1 Score: {f1_score(y_test, y_pred):.4f}")
    print(classification_report(y_test, y_pred))


 

def _get_threshold(y_true, y_prob):
    cost_fn = 5   # Cost of approving a defaulter
    cost_fp = 1   # Cost of rejecting a good applicant

    best_threshold = 0.5
    best_cost = float('inf')

    thresholds = np.arange(0.01, 0.5, 0.01)

    y_true_flat = y_true.values.ravel()

    for threshold in thresholds:
        y_pred_t = (y_prob >= threshold).astype(int)

        fn = ((y_pred_t == 0) & (y_true_flat == 1)).sum()
        fp = ((y_pred_t == 1) & (y_true_flat == 0)).sum()

        total_cost = fn * cost_fn + fp * cost_fp

        if total_cost < best_cost:
            best_cost = total_cost
            best_threshold = threshold

    print(f"Optimal threshold: {best_threshold:.3f}")
    return best_threshold


def _get_shap(best_model, X_test):
    explainer = shap.TreeExplainer(best_model)
    shap_values = explainer.shap_values(X_test)

    # Global feature importance
    shap.summary_plot(shap_values, X_test)

    # Single prediction explanation (e.g., for the FastAPI /predict endpoint)
    shap.waterfall_plot(explainer(X_test)[0])

if __name__ == "__main__":
    run_training()


######################## Results ########################
# best params:
#  {'n_estimators': 337, 'max_depth': 4, 'learning_rate': 0.02538824968297852, 'subsample': 0.8059657663119298, 
# 'colsample_bytree': 0.8571566259606593, 'min_child_weight': 8, 'gamma': 0.00021804953438735977, 'reg_alpha': 0.13505915440648095, 
# 'reg_lambda': 3.198066213010405, 'scale_pos_weight': 24.62647752160269}
# Best AUC during tuning: 0.863301333352705
# Optimal threshold: 0.490
# AUC-ROC:  0.8625
# F1 Score: 0.2687
# Classification report:
#                precision    recall  f1-score   support

#            0       0.99      0.68      0.80     20744
#            1       0.16      0.86      0.27      1472

#     accuracy                           0.69     22216
#    macro avg       0.57      0.77      0.54     22216
# weighted avg       0.93      0.69      0.77     22216

# Confusion matrix:
#  [[14070  6674]
#  [  208  1264]]


