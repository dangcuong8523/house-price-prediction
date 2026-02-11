import pandas as pd

def load_data(path):
    return pd.read_csv(path)

def preprocess(df):

    # Xử lý missing numeric
    numeric_cols = df.select_dtypes(include=["int64", "float64"]).columns
    for col in numeric_cols:
        df[col] = df[col].fillna(df[col].median())

    # Xử lý missing categorical
    cat_cols = df.select_dtypes(include=["object"]).columns
    for col in cat_cols:
        df[col] = df[col].fillna(df[col].mode()[0])

    # One-hot encoding
    df = pd.get_dummies(df, drop_first=True)

    return df
