import pandas as pd
import os
import numpy as np

def load_optimized_csv(file_path, chunk_size=None):
    
    # Colonne data note nel progetto
    date_cols = pd.Index(['start_date', 'end_date', 'birthday'])
    
    def optimize_dataframe(df):
        
        # Conversione date
        existing_dates = date_cols.intersection(df.columns)
        if not existing_dates.empty:
            df[existing_dates] = df[existing_dates].apply(
                pd.to_datetime, errors='coerce'
            )
        
        # Ottimizzazione tipi
        for col in df.columns:
            col_type = df[col].dtype
            if col_type == 'object':
                n_unique = df[col].nunique()
                if n_unique < 50 or n_unique / len(df) < 0.05:
                    df[col] = df[col].astype('category')
            elif col_type in ['int64', 'int32']:
                df[col] = pd.to_numeric(df[col], downcast='integer')
            elif col_type == 'float64':
                if df[col].dropna().apply(float.is_integer).all():
                    df[col] = df[col].round().astype('Int64')
        
        return df

    if chunk_size:
        df = pd.concat(
            [optimize_dataframe(chunk)
             for chunk in pd.read_csv(file_path, chunksize=chunk_size)],
            ignore_index=True
        )
    else:
        df = optimize_dataframe(pd.read_csv(file_path))

    mem_usage = df.memory_usage(deep=True).sum() / 1024**2
    print(f"✅ {os.path.basename(file_path)} — {len(df):,} righe | {mem_usage:.2f} MB")
    return df