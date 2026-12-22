"""
Customer Churn, Start to Finish: A Data Science Capstone

Assembled from your step-by-step solutions.
"""

import numpy as np

# Step 1 - audit_table
# ---- provided: the raw export (do not edit)
import numpy as np
import pandas as pd

def load_raw_customers(n=2000, seed=7):
    """A subscription company's customer export on 2025-01-01, as messy as real ones are."""
    rs = np.random.RandomState(seed)
    tenure = rs.randint(1, 61, size=n)
    signup = pd.Timestamp("2025-01-01") - pd.to_timedelta(tenure * 30 + rs.randint(0, 30, size=n), unit="D")
    plan = rs.choice(["basic", "standard", "premium"], size=n, p=[0.5, 0.3, 0.2])
    contract = rs.choice(["monthly", "annual"], size=n, p=[0.65, 0.35])
    base = np.where(plan == "basic", 20.0, np.where(plan == "standard", 45.0, 80.0))
    charge = np.round(base + rs.normal(0, 4, size=n), 2)
    age = rs.randint(18, 75, size=n).astype(float)
    tickets = rs.poisson(1.2, size=n).astype(int)
    logins = rs.poisson(12, size=n).astype(float)
    payment = rs.choice(["card", "bank", "paypal"], size=n, p=[0.6, 0.25, 0.15])
    score = (-0.9 + 1.5 * (contract == "monthly") - 0.04 * tenure + 0.55 * tickets
             - 0.12 * logins + 0.5 * (plan == "basic"))
    churned = rs.rand(n) < 1.0 / (1.0 + np.exp(-score))
    survey = np.where(churned & (rs.rand(n) < 0.8), rs.randint(1, 6, size=n), np.nan)

    def messy(values, share):
        styles = [str.upper, str.title, lambda s: s + " ", lambda s: " " + s]
        pick = rs.randint(0, len(styles), size=n)
        change = rs.rand(n) < share
        return [styles[pick[i]](v) if change[i] else v for i, v in enumerate(values)]

    charge_text = [("$%.2f" % c) if dollar else str(c) for c, dollar in zip(charge, rs.rand(n) < 0.7)]
    df = pd.DataFrame({
        "customer_id": np.arange(10001, 10001 + n),
        "signup_date": signup.strftime("%Y-%m-%d"),
        "plan": messy(plan, 0.25),
        "contract": messy(contract, 0.2),
        "monthly_charge": charge_text,
        "age": age,
        "support_tickets": tickets,
        "logins_last_30d": logins,
        "payment_method": payment,
        "cancel_survey_score": survey,
        "churned": np.where(churned, "Yes", "No"),
    })
    df.loc[rs.rand(n) < 0.03, "monthly_charge"] = None
    df.loc[rs.rand(n) < 0.02, "plan"] = None
    df.loc[rs.rand(n) < 0.04, "age"] = np.nan
    df.loc[rs.rand(n) < 0.01, "age"] = rs.choice([0.0, 199.0])
    df.loc[rs.rand(n) < 0.05, "logins_last_30d"] = np.nan
    df.loc[rs.rand(n) < 0.01, "support_tickets"] = -1
    df = pd.concat([df, df.iloc[rs.choice(n, size=40, replace=False)]], ignore_index=True)
    return df.iloc[rs.permutation(len(df))].reset_index(drop=True)
# ---- end provided


def audit_table(df):
    """Report rows, columns, duplicate rows, missing counts and non-numeric columns."""

    rows, columns = df.shape
    duplicate_rows = int(df.duplicated().sum())
    
    missing_counts = df.isna().sum()
    missing = {col: int(count) for col, count in missing_counts.items() if count > 0}
    
    non_numeric = [
        col for col in df.columns
        if not pd.api.types.is_numeric_dtype(df[col])
    ]
    
    return {
        "rows": int(rows),
        "columns": int(columns),
        "duplicate_rows": duplicate_rows,
        "missing": missing,
        "non_numeric": non_numeric,
    }

# Step 2 - fix_types
import pandas as pd


def fix_types(df):
    """Drop exact duplicates and give every column a usable type."""
    df = df.drop_duplicates(ignore_index =True)
    str_cols = ['plan','contract','payment_method']
    df[str_cols] = df[str_cols].apply(lambda col: col.str.strip().str.lower())
    expr = (df['monthly_charge'].str.replace(r'[$,\s]', '', regex=True).replace({'K': '*1e3', 'M': '*1e6', 'B': '*1e9'}, regex=True))
    df['monthly_charge'] = pd.to_numeric(expr.dropna().map(pd.eval)).astype('float64')
    df['signup_date'] = pd.to_datetime(df['signup_date'])
    df['churned']= df['churned'].apply(lambda x : 1 if (x=='Yes') else 0)

    return df

# Step 3 - mark_invalid
def mark_invalid(df):
    """Turn ages outside 18-100 and negative ticket counts into missing values."""
    df = df.copy()
    df['age'] = df['age'].where(df['age'].between(18, 100))
    df['support_tickets'] = df['support_tickets'].where(df['support_tickets']>=0,np.nan)
    return df

# Step 4 - churn_rate_by
def churn_rate_by(df, column):
    """Customers and churn rate for each value of column, highest rate first."""
    df=df[df[column].notna()]
    grouped = df.groupby(column)['churned'].agg(customers='count', churn_rate='mean')
    return (
        grouped.reset_index()
        .sort_values(by=['churn_rate', column], ascending=[False, True])
        .reset_index(drop=True)
    )

# Step 5 - find_leaky_columns (not yet solved)
# TODO: implement

# Step 6 - add_features (not yet solved)
# TODO: implement

# Step 7 - split_customers (not yet solved)
# TODO: implement

# Step 8 - fit_preprocessor (not yet solved)
# TODO: implement

# Step 9 - apply_preprocessor (not yet solved)
# TODO: implement

# Step 10 - baseline_metrics (not yet solved)
# TODO: implement

# Step 11 - train_model (not yet solved)
# TODO: implement

# Step 12 - evaluate_model (not yet solved)
# TODO: implement

# Step 13 - choose_threshold (not yet solved)
# TODO: implement

# Step 14 - targeting_report (not yet solved)
# TODO: implement

# Step 15 - top_drivers (not yet solved)
# TODO: implement

