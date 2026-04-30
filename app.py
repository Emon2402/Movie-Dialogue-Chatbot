import io
import json
import os
import pickle
import sys
import time

import gradio as gr
import numpy as np
import torch
import torch.nn as nn
from torch.nn import functional as F
from sentence_transformers import SentenceTransformer


sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', line_buffering=True)

# ──────────────────────────────────────────────────────────────────────────────
#  Konfiguration & Hyperparameter 
# ──────────────────────────────────────────────────────────────────────────────
QUOTES_FILE          = 'movie_quotes.json'
EMBEDDINGS_FILE      = 'quote_embeddings.npy'
VOCAB_FILE           = 'vocab.pkl'
WEIGHTS_FILE         = 'mein_modell_gewichte.pth'
RETRIEVAL_MODEL_NAME = 'sentence-transformers/all-MiniLM-L6-v2'
DEVICE               = 'cuda' if torch.cuda.is_available() else 'cpu'

# GPT Architektur
N_EMBD      = 384
N_HEAD      = 6
N_LAYER     = 6
BLOCK_SIZE  = 256
DROPOUT     = 0.2

# ──────────────────────────────────────────────────────────────────────────────
#  GPT Modell Definition 
# ──────────────────────────────────────────────────────────────────────────────


class BigramLanguageModel(nn.Module):
    def __init__(self, vocab_size):
        super().__init__()
        
        pass 

# ──────────────────────────────────────────────────────────────────────────────
#  Komponenten laden
# ──────────────────────────────────────────────────────────────────────────────
print(f"--- Lade Movie Chatbot Komponenten auf {DEVICE} ---")

retrieval_model = SentenceTransformer(RETRIEVAL_MODEL_NAME, device=DEVICE)

with open(QUOTES_FILE, 'r', encoding='utf-8') as f:
    movie_data = json.load(f)

quote_embeddings = np.load(EMBEDDINGS_FILE)

gpt_model = None
encode = None
decode = None
gpt_ready = False

if os.path.exists(WEIGHTS_FILE) and os.path.exists(VOCAB_FILE):
    try:
        from model import BigramLanguageModel 
        with open(VOCAB_FILE, 'rb') as f:
            chars = pickle.load(f)
        stoi = {ch: i for i, ch in enumerate(chars)}
        itos = {i: ch for i, ch in enumerate(chars)}
        encode = lambda s: [stoi[c] for c in s if c in stoi]
        decode = lambda l: ''.join([itos.get(i, '') for i in l])
        
        gpt_model = BigramLanguageModel(len(chars)).to(DEVICE)
        gpt_model.load_state_dict(torch.load(WEIGHTS_FILE, map_location=DEVICE))
        gpt_model.eval()
        gpt_ready = True
        print("GPT Modell erfolgreich geladen.")
    except Exception as e:
        print(f"GPT Modell konnte nicht initialisiert werden: {e}")

# ──────────────────────────────────────────────────────────────────────────────
#  Logik-Funktionen
# ──────────────────────────────────────────────────────────────────────────────

def chat_retrieval(user_input, history):
    """Sucht die beste Antwort."""
    if not user_input.strip():
        return "", history

    query_vec = retrieval_model.encode(
        user_input, 
        normalize_embeddings=True, 
        convert_to_numpy=True
    )

    # Ähnlichkeit berechnen (Dot Product)
    scores = quote_embeddings @ query_vec
    
    # Top 10 Kandidaten finden
    top_n = 10
    top_indices = np.argsort(scores)[-top_n:][::-1]
    top_scores = scores[top_indices]
    
    # Besten Kandidaten basierend auf mehreren Kriterien auswählen
    best_idx = None
    best_response = None
    
    high_similarity_threshold = 0.7
    high_similarity_indices = top_indices[top_scores >= high_similarity_threshold]
    
    if len(high_similarity_indices) > 0:
        best_idx = high_similarity_indices[0]
        best_response = movie_data[best_idx]['assistant']
        similarity = top_scores[0]
        print(f"[RETRIEVAL] High similarity match: {similarity:.4f}")
    else:
        if top_scores[0] > 0.4:  
            best_idx = top_indices[0]
            best_response = movie_data[best_idx]['assistant']
            similarity = top_scores[0]
            print(f"[RETRIEVAL] Low similarity match: {similarity:.4f}")
        else:
            best_response = "I'm not sure how to respond to that. Could you ask something else?"
            similarity = 0.0
            print(f"[RETRIEVAL] Fallback response (similarity: {top_scores[0]:.4f})")
    
    if best_idx is not None:
        found_question = movie_data[best_idx]['human'][:100]
        bot_message = f"{best_response}"
        print(f"[RETRIEVAL] Query: '{user_input}' -> Found: '{found_question}'")
    else:
        bot_message = f"{best_response}"
    
    if history and isinstance(history, list):
        if len(history) > 0:
            if isinstance(history[0], tuple):
                new_history = []
                for msg_pair in history:
                    if isinstance(msg_pair, tuple) and len(msg_pair) == 2:
                        user_msg, bot_msg = msg_pair
                        new_history.append({"role": "user", "content": user_msg})
                        new_history.append({"role": "assistant", "content": bot_msg})
                    else:
                        new_history.append(msg_pair)
                history = new_history
        else:
            history = []
    
    
    history.append({"role": "user", "content": user_input})
    history.append({"role": "assistant", "content": bot_message})
    
    return "", history

def chat_gpt(prompt, temperature=0.8):
    """Generiert Text mit dem trainierten GPT Modell."""
    if not gpt_ready:
        return "Modell nicht geladen. Bitte trainiere erst das Modell mit `model.py`."
    
   
    context_str = f"### Human: {prompt} ### Assistant:"
    x = torch.tensor(encode(context_str), dtype=torch.long, device=DEVICE).unsqueeze(0)
    
    with torch.no_grad():
       
        generated_tokens = gpt_model.generate(x, max_new_tokens=150, temperature=temperature)[0].tolist()
    
    full_text = decode(generated_tokens)
    
   
    if "### Assistant:" in full_text:
        response = full_text.split("### Assistant:")[-1].split("###")[0].strip()
    else:
        response = full_text
        
    return response

# ──────────────────────────────────────────────────────────────────────────────
#  Gradio Interface
# ──────────────────────────────────────────────────────────────────────────────

with gr.Blocks(title="Movie Dialogue AI") as demo:
    gr.HTML("""
    <style>
        .chat-container { background-color: #1a1a1a; }
        .footer { text-align: center; font-size: 0.8em; margin-top: 20px; }
    </style>
    """)
    
    gr.Markdown("# Movie Dialogue Chatbot")
    gr.Markdown("Wähle einen Modus: Antworte mit echten Zitaten oder lass die KI neue Dialoge erfinden.")

    with gr.Tabs():
        with gr.Tab("Movie Quote Chat (Real)"):
            gr.Markdown("**Modus:** Der Bot sucht die passendste Antwort aus über 200.000 echten Film-Szenen.")
            chatbot = gr.Chatbot(height=500)
            with gr.Row():
                user_msg = gr.Textbox(
                    label="Deine Nachricht", 
                    placeholder="Sag etwas wie: 'Mir geht es nicht gut' oder 'Wer bist du?'",
                    scale=4
                )
                send_btn = gr.Button("Senden ", variant="primary", scale=1)
            
            user_msg.submit(chat_retrieval, [user_msg, chatbot], [user_msg, chatbot])
            send_btn.click(chat_retrieval, [user_msg, chatbot], [user_msg, chatbot])
            gr.ClearButton([user_msg, chatbot], value="Chat löschen")

        with gr.Tab("KI Dialog Generator (GPT)"):
            status_symbol = "✅" if gpt_ready else "⚠️"
            gr.Markdown(f"**Status:** GPT Modell {status_symbol}")
            
            with gr.Row():
                gpt_prompt = gr.Textbox(label="Anfang des Dialogs", placeholder="The knight looked at the king and said...")
                gpt_temp = gr.Slider(0.5, 1.5, value=0.8, label="Kreativität (Temperature)")
            
            gpt_submit = gr.Button("Generieren ", variant="primary")
            gpt_output = gr.Markdown("### Ergebnis:\n*Noch nichts generiert*")
            
            gpt_submit.click(fn=lambda p, t: f"### Ergebnis:\n{chat_gpt(p, t)}", 
                             inputs=[gpt_prompt, gpt_temp], 
                             outputs=gpt_output)

    gr.HTML("""
    <div class='footer'>
        Entwickelt auf Basis des Cornell Movie-Dialogs Corpus.<br>
        Nutzt Sentence-Transformers für semantische Suche und ein Custom GPT für Generierung.
    </div>
    """)

if __name__ == "__main__":
    print("\nStarte Web-Interface...")
    demo.launch()