import pandas as pd

def load_upload(upload):
    if upload is None: return None
    if upload.name.lower().endswith('.csv'): return pd.read_csv(upload)
    return pd.read_excel(upload)

def clean_data(df):
    out=df.copy()
    out.columns=[str(c).strip() for c in out.columns]
    out=out.drop_duplicates()
    return out

def numeric_df(df): return df.select_dtypes(include='number')
