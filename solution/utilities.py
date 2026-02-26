# utilities.py
import os
import pandas as pd

# Funzione per leggere i ratings a blocchi
def get_ratings_chunks(file_path, chunk_size=1_000_000):
    """
    Generatore che legge il file dei ratings a blocchi.
    Accetta sia stringhe che oggetti pathlib.Path.
    """
    # Tipi ottimizzati basati sul tuo output
    # score arriva a 10, quindi int8 basta (risparmia molta RAM)
    dtype_opt = {
        'anime_id': 'int32',
        'score': 'int8',
        'num_watched_episodes': 'int32',
    }

    # Carichiamo solo le colonne necessarie per calcolare la media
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
    # consideriamo solo gli utenti che stanno effettivamente guardando l'anime
    valid_votes = chunk[(chunk['score'] >= 0) & (chunk['num_watched_episodes'] > 0)]
    
    # Raggruppa per anime e calcola somma e conteggio
    return valid_votes.groupby('anime_id')['score'].agg(['sum', 'count'])


# Funzione per dividere il file dei ratings in base allo status
def split_ratings_by_status(input_path, output_dir, chunk_size=1_000_000):
    """
    Reads the large ratings CSV file in chunks and splits it into 3 separate files 
    based on the 'status' column.
    
    Categories:
    1. Completed
    2. Plan to Watch
    3. Other (Watching, Dropped, On-Hold)
    
    This function uses 'append' mode to write to disk without loading 
    the entire dataset into RAM.
    """
    # Ensure the output directory exists
    if not os.path.exists(output_dir):
        os.makedirs(output_dir)

    # Define paths for the new files
    files = {
        'completed': os.path.join(output_dir, 'ratings_completed.csv'),
        'plan_to_watch': os.path.join(output_dir, 'ratings_plan_to_watch.csv'),
        'other': os.path.join(output_dir, 'ratings_other.csv') # watching, dropped, on_hold
    }

    # Remove existing files if they exist (to ensure we start fresh and don't append to old runs)
    for f in files.values():
        if os.path.exists(f):
            os.remove(f)

    # Flag to write the header only for the first chunk
    first_chunk = True

    print(f"Starting file separation from: {input_path}")
    print(f"Output directory: {output_dir}")
    print("Processing...", end=" ")

    # Use a context manager to read in chunks
    # We load only necessary columns if possible, but here we keep all columns for the split
    with pd.read_csv(input_path, chunksize=chunk_size) as reader:
        for i, chunk in enumerate(reader):
            
            # 1. Filter the DataFrame by status
            df_completed = chunk[chunk['status'] == 'completed']
            df_plan = chunk[chunk['status'] == 'plan_to_watch']
            # Everything else (watching, dropped, on_hold)
            df_other = chunk[~chunk['status'].isin(['completed', 'plan_to_watch'])]

            # 2. Write to disk in 'append' mode ('a')
            # header=first_chunk ensures we write column names only once at the beginning
            if not df_completed.empty:
                df_completed.to_csv(files['completed'], mode='a', index=False, header=first_chunk)
            
            if not df_plan.empty:
                df_plan.to_csv(files['plan_to_watch'], mode='a', index=False, header=first_chunk)
                
            if not df_other.empty:
                df_other.to_csv(files['other'], mode='a', index=False, header=first_chunk)

            first_chunk = False # Turn off header writing for subsequent chunks
            
            # Visual feedback (one dot every chunk)
            if i % 5 == 0:
                print(".", end="", flush=True)

    print(f"\n Done! The file has been split into 3 datasets in '{output_dir}'.")

 # Funzione per processare e pulire il file dei ratings   
def process_and_clean_ratings(file_path):
    """
    Loads a ratings CSV file with optimized types, removes duplicates,
    checks for zero scores, and overwrites the file if changes are made.
    
    Returns:
        pd.DataFrame: The cleaned dataframe ready for analysis.
    """
    filename = os.path.basename(file_path)
    print(f"Processing file: {filename}")
    
    # 1. Define optimized data types
    optimized_dtypes = {
        'anime_id': 'int32',
        'score': 'int8',
        'num_watched_episodes': 'uint16',
        'username': 'category' 
    }
    
    # Load data
    df = pd.read_csv(file_path, dtype=optimized_dtypes)
    
    # Memory usage check
    mem_usage = df.memory_usage(deep=True).sum() / 1024**2
    print(f"Dataset loaded. Rows: {len(df):,}")
    print(f"Memory Usage: {mem_usage:.2f} MB")
    
    # 2. Duplicate Check & Removal
    initial_rows = len(df)
    # Drop duplicates keeping the last occurrence
    df_clean = df.drop_duplicates(subset=['username', 'anime_id', 'score'], keep='last')
    num_duplicates = initial_rows - len(df_clean)
    
    print("-" * 40)
    print(f"Duplicate pairs found: {num_duplicates}")
    
    # 3. Save to disk if needed
    if num_duplicates > 0:
        print(f"Removing duplicates and overwriting {filename}...")
        df_clean.to_csv(file_path, index=False)
        print("✅ File successfully updated on disk.")
    else:
        print("No changes needed. File on disk is already clean.")
        
    # 4. Zero Score Analysis
    print("-" * 40)
    zero_scores = (df_clean['score'] == 0).sum()
    percent_zeros = (zero_scores / len(df_clean)) * 100 if len(df_clean) > 0 else 0
    
    print(f"Entries with Score = 0 (Unrated): {zero_scores:,}")
    print(f"Percentage of 'Zero' scores: {percent_zeros:.2f}%")
    
    return df_clean

# Funzione per pulire una colonna che contiene stringhe di liste
def clean_list_column(df, column_name):
    """
    Cleans a column that contains stringified lists (e.g., "['Action', 'Comedy']").
    Converts it to a clean comma-separated string (e.g., "Action, Comedy").
    Empty lists "[]" become empty strings or NaN.
    """
    # Remove brackets and single quotes
    clean_series = df[column_name].astype(str).str.replace(r"[\[\]']", "", regex=True)
    
    # Optional: Replace empty strings result with valid NaN or keep empty
    # clean_series = clean_series.replace("", pd.NA) 
    
    return clean_series

# Funzione per pulire più colonne contemporaneamente
def clean_text_lists(df, columns_list):
    """
    Cleans multiple columns in the dataframe that contain stringified lists.
    Applies the cleaning function to each specified column without using loops.
    Returns the modified dataframe.
    """
    # check which columns actually exist in the dataframe
    valid_cols = [c for c in columns_list if c in df.columns]
    
    if valid_cols:
        # Apply the regex to all columns at once 
        df[valid_cols] = df[valid_cols].astype(str).replace(
            to_replace=r"[\[\]']", value="", regex=True
        )
    return df

# Funzione per ottimizzare i tipi di dati del dataframe degli anime
def optimize_anime_dtypes(df):
    """
    Optimizes the data types of specific columns in the anime details dataframe.
    Converts categorical columns to 'category' dtype and integer columns to nullable Int64 dtype.
    Returns the modified dataframe.
    1. Categorical Columns: 'type', 'status', 'source', 'rating', 'season'
    2. Nullable Integer Columns: 'episodes', 'rank', 'popularity', 'members', 'favorites', 'scored_by'
    """
    # 1. Categorie
    cat_cols = ['type', 'status', 'source', 'rating', 'season', 
        'genres', 'studios', 'themes', 'demographics', 
        'producers', 'licensors', 'streaming', 'explicit_genres']
    existing_cat = [c for c in cat_cols if c in df.columns]
    df[existing_cat] = df[existing_cat].astype('category')
    
    # 2. Interi Nullabili (Int64)
    int_cols = ['episodes', 'rank', 'popularity', 'members', 'favorites', 'scored_by']
    existing_int = [c for c in int_cols if c in df.columns]
    
    # Applica to_numeric su tutte le colonne insieme
    df[existing_int] = df[existing_int].apply(pd.to_numeric, errors='coerce')
    df[existing_int] = df[existing_int].round().astype('Int64')
    
    return df

# Funzione per analizzare i dati mancanti in un DataFrame
def analyze_missing_data(df):
    """
    Returns a DataFrame summarizing missing data in the input DataFrame.
    The summary includes the count and percentage of missing values per column,
    sorted from the most to the least missing.
    """
    # Count missing values per column
    missing_count = df.isnull().sum()
    
    # Filter only columns with at least one missing value
    missing_count = missing_count[missing_count > 0]
    
    # Calculate the percentage 
    missing_percent = (missing_count / len(df)) * 100
    
    # Create a DataFrame for the report
    missing_df = pd.DataFrame({
        'Missing Values': missing_count,
        'Percentage (%)': missing_percent
    })
    
    # Sort from most to least missing
    return missing_df.sort_values(by='Percentage (%)', ascending=False)

# Funzione per estrarre il genere principale da una stringa di generi
def get_primary_genre(genre_str):
    """
    Estrae il genere principale (il primo della lista) da una stringa.
    Gestisce formati tipo "['Action', 'Comedy']" o valori mancanti.
    """
    import pandas as pd # Lo mettiamo qui per sicurezza, o in cima al file
    
    if pd.isna(genre_str) or genre_str == '[]':
        return 'Unknown'
    
    # Pulisce la stringa rimuovendo parentesi e apici, poi divide per virgola
    cleaned = str(genre_str).replace('[', '').replace(']', '').replace("'", "").split(',')
    
    # Restituisce il primo elemento pulito dagli spazi
    return cleaned[0].strip()