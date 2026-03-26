# GuarraouiBubbico_HCI_Project

## Esecuzione Notebook (Conda)

Questo progetto e' pensato per essere eseguito con un ambiente Conda dedicato.

### 1) Creazione ambiente

```bash
conda create -n hci-env python=3.10 -y
conda activate hci-env
```

### 2) Installazione dipendenze

```bash
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

### 3) Registrazione kernel Jupyter

```bash
python -m ipykernel install --user --name hci-env --display-name "Python (hci-env)"
```

### 4) Avvio e apertura notebook

```bash
jupyter lab
```

Aprire i notebook nella cartella `solution/` e selezionare il kernel `Python (hci-env)`.

## Note

- Usare sempre lo stesso ambiente (`hci-env`) per installazione pacchetti ed esecuzione notebook.
- Se compare un errore di import (es. folium), verificare di aver selezionato il kernel corretto.