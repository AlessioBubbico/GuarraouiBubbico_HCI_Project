from pathlib import Path

import pandas as pd


def check_chunk_duplicates(csv_path, col1, col2, chunksize=1_000_000, max_examples=10):
	"""Controlla se esistono righe duplicate guardando solo due colonne.

	Legge il CSV a pezzi (chunk) per non caricare tutto in RAM.
	Considera duplicate le righe che hanno la stessa combinazione (col1, col2).

	Parametri
	---------
	csv_path : str o Path
		Percorso del file CSV.
	col1, col2 : str
		Nomi delle due colonne da usare per il confronto (es. "user_name", "anime_id").
	chunksize : int
		Numero di righe per chunk.
	max_examples : int
		Numero massimo di esempi di coppie duplicate da stampare.
	"""

	csv_path = Path(csv_path)

	seen = set()          # coppie (val_col1, val_col2) già viste
	dup_pairs = set()     # coppie che risultano duplicate almeno una volta

	total_rows = 0

	for i, chunk in enumerate(pd.read_csv(csv_path, chunksize=chunksize)):
		print(f"Chunk {i + 1} -> shape {chunk.shape}")
		total_rows += len(chunk)

		if col1 not in chunk.columns or col2 not in chunk.columns:
			raise ValueError(f"Mancano le colonne '{col1}' o '{col2}' nel file.")

		for v1, v2 in zip(chunk[col1], chunk[col2]):
			key = (v1, v2)
			if key in seen:
				dup_pairs.add(key)
			else:
				seen.add(key)

	print("\nRighe totali scansionate:", total_rows)
	print("Numero di combinazioni (" + col1 + ", " + col2 + ") duplicate:", len(dup_pairs))

	if dup_pairs:
		print("\nEsempi di coppie duplicate:")
		for i, key in enumerate(dup_pairs):
			if i >= max_examples:
				break
			print("  ", key)

	return dup_pairs

