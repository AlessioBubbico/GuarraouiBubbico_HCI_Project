# utilities.py
import pandas as pd

def get_ratings_chunks(file_path, chunk_size=1_000_000):
    """
    Generatore che legge il file dei ratings a blocchi.
    Accetta sia stringhe che oggetti pathlib.Path.
    """
    # Tipi ottimizzati basati sul tuo output
    # score arriva a 10, quindi int8 basta (risparmia molta RAM)
    dtype_opt = {
        'anime_id': 'int32',
        'score': 'int8' 
    }
    
    # Carichiamo solo le colonne necessarie per calcolare la media
    return pd.read_csv(
        file_path, 
        chunksize=chunk_size, 
        dtype=dtype_opt, 
        usecols=['anime_id', 'score'] 
    )

def calculate_chunk_stats(chunk):
    """
    Riceve un DataFrame (chunk), filtra i voti validi,
    raggruppa per anime_id e restituisce somma e conteggio.
    """
    # IMPORTANTE: Su MyAnimeList, score=0 significa spesso "non votato" 
    # (es. status 'plan_to_watch'). Li rimuoviamo per non falsare la media.
    valid_votes = chunk[chunk['score'] > 0]
    
    # Raggruppa per anime e calcola somma e conteggio
    return valid_votes.groupby('anime_id')['score'].agg(['sum', 'count'])