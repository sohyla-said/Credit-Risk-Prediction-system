from airflow import DAG
from airflow.operators.python import PythonOperator
from datetime import datetime
import sys, os

# Make src/ importable inside Airflow's environment
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src'))

from src.preprocessing import run_preprocessing
from src.main_model import run_training

with DAG(
    dag_id="credit_risk_pipeline",  # unique name for the DAG
    start_date=datetime(2026, 6, 6), # tells Airflow "this DAG exists from this date onwards
    # schedule_interval="@weekly",   
    schedule_interval="None",  #  how often Airflow automatically runs the DAG, None to trigger manually
    catchup=False,  # ignore all that history and only run going forward.
    tags=["credit-risk", "ml"],
) as dag:

    preprocess_task = PythonOperator(
        task_id="preprocessing",
        python_callable=run_preprocessing,
        op_kwargs={
            "raw_path":   "/opt/airflow/data/cs-training.csv",
            "data_dir":   "/opt/airflow/data",
            "models_dir": "/opt/airflow/models",
        },
    )

    train_task = PythonOperator(
        task_id="model_training",
        python_callable=run_training,
        op_kwargs={
            "data_dir":        "/opt/airflow/data",
            "models_dir":      "/opt/airflow/models",
            "n_trials":        50,
            "experiment_name": "credit_risk_xgboost",
        },
    )

    preprocess_task >> train_task