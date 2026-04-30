import io
import json
import os
import sys
import time
import numpy as np
import torch
from sentence_transformers import SentenceTransformer


sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', line_buffering=True)

# ──────────────────────────────────────────────────────────────────────────────
#  Konfiguration
# ──────────────────────────────────────────────────────────────────────────────
QUOTES_FILE     = 'movie_quotes.json'
EMBEDDINGS_FILE = 'quote_embeddings.npy'
MODEL_NAME      = 'sentence-transformers/all-MiniLM-L6-v2'
BATCH_SIZE      = 512
DEVICE          = 'cuda' if torch.cuda.is_available() else 'cpu'

def main():
    print(f"--- Starte Index-Erstellung auf {DEVICE.upper()} ---")

    # 1. Daten laden
    if not os.path.exists(QUOTES_FILE):
        print(f"Fehler: '{QUOTES_FILE}' nicht gefunden. Führe erst prepare_data.py aus!")
        return

    print(f"[1/3] Lade Dialog-Paare aus '{QUOTES_FILE}'...")
    with open(QUOTES_FILE, 'r', encoding='utf-8') as f:
        quotes_data = json.load(f)
    

    quotes_to_encode = [item["human"] for item in quotes_data]
    print(f"    Gefunden: {len(quotes_to_encode):,} Dialog-Paare.")

    # 2. Modell laden
    print(f"[2/3] Lade Sentence-Transformer '{MODEL_NAME}'...")
    model = SentenceTransformer(MODEL_NAME, device=DEVICE)

    # 3. Encoding
    print(f"[3/3] Berechne Embeddings (Batch Size: {BATCH_SIZE})...")
    t0 = time.time()
    
    embeddings = model.encode(
        quotes_to_encode,
        batch_size=BATCH_SIZE,
        show_progress_bar=True,
        convert_to_numpy=True,
        normalize_embeddings=True  
    )

    # 4. Speichern
    elapsed = time.time() - t0
    print(f"Encoding abgeschlossen in {elapsed:.1f}s.")
    
    np.save(EMBEDDINGS_FILE, embeddings)
    print(f"Embeddings gespeichert in '{EMBEDDINGS_FILE}'.")
    print("="*50)
    print("Fertig! Du kannst jetzt 'app.py' starten.")

if __name__ == "__main__":
    main()