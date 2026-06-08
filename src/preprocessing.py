import pandas as pd
import numpy as np
from imblearn.over_sampling import SMOTE
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import RobustScaler
from sklearn.ensemble import RandomForestClassifier
import joblib, os

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

def run_preprocessing(
    raw_path: str = None,
    data_dir: str = None,
    models_dir: str = None,
):
    raw_path   = raw_path   or os.path.join(BASE_DIR, "data", "cs-training.csv")
    data_dir   = data_dir   or os.path.join(BASE_DIR, "data")
    models_dir = models_dir or os.path.join(BASE_DIR, "models")
    os.makedirs(data_dir,   exist_ok=True)
    os.makedirs(models_dir, exist_ok=True)

    # ── Load ──────────────────────────────────────────────────────────────────
    data = pd.read_csv(raw_path)
    data = data.drop(columns=['Unnamed: 0'])

    # ── Remove invalid rows ───────────────────────────────────────────────────
    data = data[data['age'] > 0]
    cols_late = [
        "NumberOfTime30-59DaysPastDueNotWorse",
        "NumberOfTimes90DaysLate",
        "NumberOfTime60-89DaysPastDueNotWorse",
    ]
    data = data[~(data[cols_late].isin([98, 96])).any(axis=1)]
    data = data[data['MonthlyIncome'] != 0]

    # ── Split ─────────────────────────────────────────────────────────────────
    X = data.drop(columns=['SeriousDlqin2yrs'])
    y = data['SeriousDlqin2yrs']
    X_temp, X_test, y_temp, y_test = train_test_split(
        X, y, test_size=0.15, random_state=42, stratify=y)
    X_train, X_val, y_train, y_val = train_test_split(
        X_temp, y_temp, test_size=0.1765, random_state=42, stratify=y_temp)
    for df in [X_train, X_val, X_test, y_train, y_val, y_test]:
        df.reset_index(drop=True, inplace=True)

    # ── Impute (fit on train only) ────────────────────────────────────────────
    income_median    = X_train['MonthlyIncome'].median()
    dependents_median = X_train['NumberOfDependents'].median()
    for df in [X_train, X_val, X_test]:
        df['MonthlyIncome']      = df['MonthlyIncome'].fillna(income_median)
        df['NumberOfDependents'] = df['NumberOfDependents'].fillna(dependents_median)

    # ── Outlier caps (fit on train only) ─────────────────────────────────────
    util_cap = 1.5
    debt_cap = X_train['DebtRatio'].quantile(0.99)
    for df in [X_train, X_val, X_test]:
        df['RevolvingUtilizationOfUnsecuredLines'] = \
            df['RevolvingUtilizationOfUnsecuredLines'].clip(upper=util_cap)
        df['DebtRatio'] = df['DebtRatio'].clip(upper=debt_cap)

    # ── Feature engineering ───────────────────────────────────────────────────
    def engineer_features(df):
        df = df.copy()
        df['delinquency_score'] = (
            df['NumberOfTime30-59DaysPastDueNotWorse'] * 1 +
            df['NumberOfTime60-89DaysPastDueNotWorse'] * 2 +
            df['NumberOfTimes90DaysLate'] * 3
        )
        df['ever_delinquent']  = (df['delinquency_score'] > 0).astype(int)
        df['worst_delinquency'] = 0
        df.loc[df['NumberOfTime30-59DaysPastDueNotWorse'] > 0, 'worst_delinquency'] = 1
        df.loc[df['NumberOfTime60-89DaysPastDueNotWorse'] > 0, 'worst_delinquency'] = 2
        df.loc[df['NumberOfTimes90DaysLate'] > 0,              'worst_delinquency'] = 3
        df['delinquency_rate'] = df['delinquency_score'] / \
            (df['NumberOfOpenCreditLinesAndLoans'] + 1)
        df['monthly_debt_amount']  = df['DebtRatio'] * df['MonthlyIncome']
        df['disposable_income']    = df['MonthlyIncome'] * (1 - df['DebtRatio'])
        df['income_per_dependent'] = df['MonthlyIncome'] / \
            (df['NumberOfDependents'] + 1)
        df['high_utilization'] = \
            (df['RevolvingUtilizationOfUnsecuredLines'] > 0.7).astype(int)
        total_lines = (df['NumberOfOpenCreditLinesAndLoans'] +
                       df['NumberRealEstateLoansOrLines'])
        df['real_estate_ratio']    = df['NumberRealEstateLoansOrLines'] / \
            (total_lines + 1)
        df['age_utilization_risk'] = df['RevolvingUtilizationOfUnsecuredLines'] / \
            (df['age'] + 1)
        return df

    X_train = engineer_features(X_train)
    X_val   = engineer_features(X_val)
    X_test  = engineer_features(X_test)

    # ── Log transforms ────────────────────────────────────────────────────────
    def log_transform(df):
        df = df.copy()
        for col in ['MonthlyIncome', 'DebtRatio', 'income_per_dependent']:
            df[col] = np.log1p(df[col])
        for col in ['monthly_debt_amount', 'disposable_income']:
            df[col] = np.log1p(df[col].clip(lower=0))
        return df

    X_train = log_transform(X_train)
    X_val   = log_transform(X_val)
    X_test  = log_transform(X_test)

    # ── Feature selection (fit on train only) ─────────────────────────────────
    rf = RandomForestClassifier(
        n_estimators=100, random_state=42, n_jobs=-1, class_weight='balanced')
    rf.fit(X_train, y_train)
    importances_df = (
        pd.DataFrame({'feature': X_train.columns,
                      'importance': rf.feature_importances_})
        .sort_values('importance', ascending=False)
        .reset_index(drop=True)
    )
    threshold = importances_df['importance'].mean() * 0.5
    selected  = importances_df[
        importances_df['importance'] >= threshold]['feature'].tolist()
    X_train = X_train[selected]
    X_val   = X_val[selected]
    X_test  = X_test[selected]

    # ── Drop correlated features ──────────────────────────────────────────────
    cols_to_drop = [
        c for c in ['RevolvingUtilizationOfUnsecuredLines',
                    'DebtRatio', 'income_per_dependent']
        if c in X_train.columns
    ]
    X_train = X_train.drop(columns=cols_to_drop)
    X_val   = X_val.drop(columns=cols_to_drop)
    X_test  = X_test.drop(columns=cols_to_drop)

    # ── Scale (fit on train only) ─────────────────────────────────────────────
    scaler = RobustScaler()
    X_train_scaled = pd.DataFrame(
        scaler.fit_transform(X_train), columns=X_train.columns)
    X_val_scaled   = pd.DataFrame(
        scaler.transform(X_val),   columns=X_val.columns)
    X_test_scaled  = pd.DataFrame(
        scaler.transform(X_test),  columns=X_test.columns)

    # ── SMOTE (train only) ────────────────────────────────────────────────────
    smote = SMOTE(random_state=42)
    X_train_res, y_train_res = smote.fit_resample(X_train_scaled, y_train)
    X_train_res = pd.DataFrame(X_train_res, columns=X_train.columns)

    # ── Save artifacts ────────────────────────────────────────────────────────
    X_train.to_csv(os.path.join(data_dir, 'X_train_raw.csv'), index=False)
    X_val.to_csv(  os.path.join(data_dir, 'X_val_raw.csv'),   index=False)
    X_test.to_csv( os.path.join(data_dir, 'X_test_raw.csv'),  index=False)
    y_train.to_csv(os.path.join(data_dir, 'y_train_raw.csv'), index=False)

    X_train_res.to_csv(os.path.join(data_dir, 'X_train.csv'), index=False)
    X_val_scaled.to_csv(os.path.join(data_dir, 'X_val.csv'),  index=False)
    X_test_scaled.to_csv(os.path.join(data_dir, 'X_test.csv'),index=False)
    pd.Series(y_train_res, name='target').to_csv(os.path.join(data_dir, 'y_train.csv'), index=False)
    y_val.to_csv( os.path.join(data_dir, 'y_val.csv'),  index=False, header=['target'])
    y_test.to_csv(os.path.join(data_dir, 'y_test.csv'), index=False, header=['target'])

    stats = {
        'income_median':     income_median,
        'dependents_median': dependents_median,
        'util_cap':          util_cap,
        'debt_cap':          debt_cap,
        'selected_features': selected,
        'final_features':    X_train.columns.tolist(),
    }
    joblib.dump(scaler, os.path.join(models_dir, 'scaler.pkl'))
    joblib.dump(stats,  os.path.join(models_dir, 'preprocessing_stats.pkl'))
    print("Preprocessing complete.")

if __name__ == "__main__":
    run_preprocessing()