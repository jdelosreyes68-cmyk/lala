from io import BytesIO
import pandas as pd

def csv_bytes(df): return df.to_csv(index=False).encode()
def xlsx_bytes(df):
    b=BytesIO()
    with pd.ExcelWriter(b,engine='openpyxl') as w: df.to_excel(w,index=False)
    return b.getvalue()
