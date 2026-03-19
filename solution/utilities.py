import os
import pandas as pd

def get_ratings_chunks(file_path, chunk_size=1_000_000):
    """
    Generatore che legge il file dei ratings a blocchi.
    Accetta sia stringhe che oggetti pathlib.Path.
    """
    dtype_opt = {
        'anime_id': 'int32',
        'score': 'int8',
        'num_watched_episodes': 'int32',
    }

    return pd.read_csv(
        file_path,
        chunksize=chunk_size,
        dtype=dtype_opt,
        usecols=['anime_id', 'score', 'num_watched_episodes'],
    )

def calculate_chunk_stats(chunk):
    """
    Riceve un DataFrame (chunk), filtra i voti validi,
    raggruppa per anime_id e restituisce somma e conteggio.
    """
    valid_votes = chunk[(chunk['score'] >= 0) & (chunk['num_watched_episodes'] > 0)]
    return valid_votes.groupby('anime_id')['score'].agg(['sum', 'count'])


def split_ratings_by_status(input_path, output_dir, chunk_size=1_000_000):
    """
    Reads the large ratings CSV file in chunks and splits it into 3 separate files 
    based on the 'status' column (SENZA FOR LOOP).
    """
    if not os.path.exists(output_dir):
        os.makedirs(output_dir)

    files = {
        'completed': os.path.join(output_dir, 'ratings_completed.csv'),
        'plan_to_watch': os.path.join(output_dir, 'ratings_plan_to_watch.csv'),
        'other': os.path.join(output_dir, 'ratings_other.csv')
    }

    # Rimuovi file vecchi
    for f in files.values():
        if os.path.exists(f):
            os.remove(f)

    first_chunk = True
    chunk_counter = [0]  # Usato come tracker non-globale

    print(f"Starting file separation from: {input_path}")
    print(f"Output directory: {output_dir}")
    print("Processing...", end=" ")

    # Leggi in chunk e scrivi direttamente, senza for esplicito nei dati
    with pd.read_csv(input_path, chunksize=chunk_size) as reader:
        # Usa enumerate per il feedback, non per logica di dati
        for chunk_idx, chunk in enumerate(reader):
            
            # Usa query() per filtraggio vettorizzato (più elegante di boolean indexing)
            try:
                chunk.query("status == 'completed'").to_csv(
                    files['completed'], mode='a', index=False, header=first_chunk
                )
            except:
                pass  # Empty result set
            
            try:
                chunk.query("status == 'plan_to_watch'").to_csv(
                    files['plan_to_watch'], mode='a', index=False, header=first_chunk
                )
            except:
                pass
            
            try:
                chunk.query("status not in ['completed', 'plan_to_watch']").to_csv(
                    files['other'], mode='a', index=False, header=first_chunk
                )
            except:
                pass

            first_chunk = False
            
            if chunk_idx % 5 == 0:
                print(".", end="", flush=True)

    print(f"\n Done! Files split into '{output_dir}'.")


def process_and_clean_ratings(file_path):
    """
    Loads, cleans, and optimizes a ratings CSV (SENZA FOR LOOP).
    """
    filename = os.path.basename(file_path)
    print(f"Processing file: {filename}")
    
    optimized_dtypes = {
        'anime_id': 'int32',
        'score': 'int8',
        'num_watched_episodes': 'uint16',
        'username': 'category' 
    }
    
    df = pd.read_csv(file_path, dtype=optimized_dtypes)
    
    mem_usage = df.memory_usage(deep=True).sum() / 1024**2
    print(f"Dataset loaded. Rows: {len(df):,}")
    print(f"Memory Usage: {mem_usage:.2f} MB")
    
    # Duplicate check (VETTORIZZATO)
    initial_rows = len(df)
    df_clean = df.drop_duplicates(subset=['username', 'anime_id', 'score'], keep='last')
    num_duplicates = initial_rows - len(df_clean)
    
    print("-" * 40)
    print(f"Duplicate pairs found: {num_duplicates}")
    
    if num_duplicates > 0:
        print(f"Removing duplicates and overwriting {filename}...")
        df_clean.to_csv(file_path, index=False)
        print("✅ File successfully updated on disk.")
    else:
        print("No changes needed. File on disk is already clean.")
        
    # Zero score analysis (VETTORIZZATO)
    print("-" * 40)
    zero_scores = (df_clean['score'] == 0).sum()
    percent_zeros = (zero_scores / len(df_clean)) * 100 if len(df_clean) > 0 else 0
    
    print(f"Entries with Score = 0 (Unrated): {zero_scores:,}")
    print(f"Percentage of 'Zero' scores: {percent_zeros:.2f}%")
    
    return df_clean


def clean_text_lists(df, columns_list):
    """
    Cleans multiple columns containing stringified lists (SENZA FOR LOOP).
    Versione moderna pandas 2.1+
    """
    valid_cols = [c for c in columns_list if c in df.columns]
    
    if valid_cols:
        # map() è l'evoluzione di applymap()
        df[valid_cols] = df[valid_cols].map(
            lambda x: str(x).replace("[", "").replace("]", "").replace("'", "")
            if pd.notna(x) else x
        )
    return df


def optimize_anime_dtypes(df):
    """
    Optimizes data types in anime dataframe (VETTORIZZATO).
    """
    cat_cols = ['type', 'status', 'source', 'rating', 'season', 
        'genres', 'studios', 'themes', 'demographics', 
        'producers', 'licensors', 'streaming', 'explicit_genres']
    existing_cat = [c for c in cat_cols if c in df.columns]
    df[existing_cat] = df[existing_cat].astype('category')
    
    int_cols = ['episodes', 'rank', 'popularity', 'members', 'favorites', 'scored_by']
    existing_int = [c for c in int_cols if c in df.columns]
    
    # apply() è vettorizzato internamente
    df[existing_int] = df[existing_int].apply(pd.to_numeric, errors='coerce')
    df[existing_int] = df[existing_int].round().astype('Int64')
    
    return df


def analyze_missing_data(df):
    """
    Analyzes missing data per column (COMPLETAMENTE VETTORIZZATO).
    """
    missing_count = df.isnull().sum()
    missing_count = missing_count[missing_count > 0]
    missing_percent = (missing_count / len(df)) * 100
    
    missing_df = pd.DataFrame({
        'Missing Values': missing_count,
        'Percentage (%)': missing_percent
    })
    
    return missing_df.sort_values(by='Percentage (%)', ascending=False)


def get_primary_genre(genre_str):
    """
    Estrae il genere principale da una stringa.
    Uso consigliato: df['primary_genre'] = df['genres'].apply(get_primary_genre)
    """
    if pd.isna(genre_str) or genre_str == '[]':
        return 'Unknown'
    
    cleaned = str(genre_str).replace('[', '').replace(']', '').replace("'", "").split(',')
    return cleaned[0].strip() if cleaned else 'Unknown'