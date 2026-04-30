# Movie Dialogue Chatbot (GPT-aber-cool)

A dual-mode chatbot that can either retrieve real movie quotes or generate new dialogue using a GPT-style transformer model.

## Features

- **Retrieval Mode**: Searches through 200,000+ real movie dialogue pairs using sentence-transformers
- **Generation Mode**: Generates new movie-style dialogue using a custom GPT model
- **Web Interface**: Gradio-based UI with tabs for both modes
- **Movie Database**: Built on the Cornell Movie-Dialogs Corpus

## Project Structure

```
GPT-aber-cool/
├── app.py              # Main application with Gradio interface
├── model.py            # GPT model definition and training code
├── build_index.py      # Creates embeddings index for retrieval
├── prepare_data.py     # Processes raw movie data into JSON format
├── requirements.txt    # Python dependencies
├── movie_lines.txt     # Raw movie dialogue data (source)
└── README.md           # This file
```

## Setup

1. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

2. **Prepare the data:**
   ```bash
   python prepare_data.py
   ```
   This creates `movie_quotes.json` from `movie_lines.txt`

3. **Build the retrieval index:**
   ```bash
   python build_index.py
   ```
   This creates `quote_embeddings.npy` (requires GPU for speed)

4. **Train the GPT model (optional):**
   ```bash
   python model.py
   ```
   This trains the model and saves weights to `mein_modell_gewichte.pth`

5. **Run the application:**
   ```bash
   python app.py
   ```
   Open your browser to the displayed URL (usually http://localhost:7860)

## Usage

The web interface has two tabs:

### 1. Movie Quote Chat (Retrieval)
- Searches through real movie quotes
- Returns the most relevant response based on semantic similarity
- Uses sentence-transformers/all-MiniLM-L6-v2 for embeddings

### 2. KI Dialog Generator (GPT)
- Generates new dialogue in movie style
- Adjustable creativity (temperature) slider
- Requires trained model weights (`mein_modell_gewichte.pth`)

## Regenerating Files

If you need to regenerate any of the excluded files:

1. **Processed data:** Run `python prepare_data.py` → `movie_quotes.json`
2. **Embeddings:** Run `python build_index.py` → `quote_embeddings.npy`
3. **Model weights:** Run `python model.py` → `mein_modell_gewichte.pth`
4. **Vocabulary:** Created automatically during training → `vocab.pkl`

## Dependencies

- torch
- sentence-transformers
- numpy
- gradio

## Notes

- The `.gitignore` excludes large generated files (embeddings, model weights, processed data)
- Keep `movie_lines.txt` as it's the original data source
- Training the GPT model requires significant GPU memory (RTX 3070 recommended)
- The retrieval index uses ~324MB when generated

## License

This project uses the Cornell Movie-Dialogs Corpus. Please respect the original dataset's terms of use.