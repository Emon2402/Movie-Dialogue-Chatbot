import pickle
import torch
import torch.nn as nn
from torch.nn import functional as F


# ── Hyperparameters ───────────────────────────────────────────────────────────
batch_size    = 128    
block_size    = 256    
max_iters     = 5000   
eval_interval = 500
learning_rate = 3e-4
device        = 'cuda' if torch.cuda.is_available() else 'cpu'
eval_iters    = 200
n_embd        = 384   
n_head        = 6      
n_layer       = 6      
dropout       = 0.2



# ── Attention head ────────────────────────────────────────────────────────────
class Head(nn.Module):
    """Single causal self-attention head."""

    def __init__(self, head_size):
        super().__init__()
        self.key   = nn.Linear(n_embd, head_size, bias=False)
        self.query = nn.Linear(n_embd, head_size, bias=False)
        self.value = nn.Linear(n_embd, head_size, bias=False)
        self.register_buffer('tril', torch.tril(torch.ones(block_size, block_size)))
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        B, T, C = x.shape
        k = self.key(x)    # (B, T, head_size)
        q = self.query(x)  # (B, T, head_size)

        head_size = k.shape[-1]  

        # Scaled dot-product attention
        wei = q @ k.transpose(-2, -1) * head_size**-0.5  # (B, T, T)
        wei = wei.masked_fill(self.tril[:T, :T] == 0, float('-inf'))
        wei = F.softmax(wei, dim=-1)
        wei = self.dropout(wei)

        v   = self.value(x)   # (B, T, head_size)
        out = wei @ v         # (B, T, head_size)
        return out


# ── Multi-head attention ──────────────────────────────────────────────────────
class MultiHeadAttention(nn.Module):
    """Multiple heads of self-attention running in parallel."""

    def __init__(self, num_heads, head_size):
        super().__init__()
        self.heads   = nn.ModuleList([Head(head_size) for _ in range(num_heads)])
        self.proj    = nn.Linear(n_embd, n_embd)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        out = torch.cat([h(x) for h in self.heads], dim=-1)
        out = self.dropout(self.proj(out))  
        return out


# ── Feed-forward block ────────────────────────────────────────────────────────
class FeedForward(nn.Module):


    def __init__(self, n_embd):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(n_embd, 4 * n_embd),
            nn.ReLU(),
            nn.Linear(4 * n_embd, n_embd),
            nn.Dropout(dropout),
        )

    def forward(self, x):
        return self.net(x)


# ── Transformer block ─────────────────────────────────────────────────────────
class Block(nn.Module):


    def __init__(self, n_embd, n_head):
        super().__init__()
        head_size = n_embd // n_head
        self.sa   = MultiHeadAttention(n_head, head_size)
        self.ffwd = FeedForward(n_embd)
        self.ln1  = nn.LayerNorm(n_embd)
        self.ln2  = nn.LayerNorm(n_embd)

    def forward(self, x):
        x = x + self.sa(self.ln1(x))    # residual + attention
        x = x + self.ffwd(self.ln2(x))  # residual + FFN
        return x


# ── Full language model ───────────────────────────────────────────────────────
class BigramLanguageModel(nn.Module):

    def __init__(self, vocab_size_arg):
        super().__init__()
        self.token_embedding_table    = nn.Embedding(vocab_size_arg, n_embd)
        self.position_embedding_table = nn.Embedding(block_size, n_embd)
        
        self.blocks = nn.Sequential(
            *[Block(n_embd, n_head) for _ in range(n_layer)],
            nn.LayerNorm(n_embd),
        )
        self.lm_head = nn.Linear(n_embd, vocab_size_arg)

    def forward(self, idx, targets=None):
        B, T = idx.shape
        tok_emb = self.token_embedding_table(idx)                                  # (B, T, C)
        pos_emb = self.position_embedding_table(torch.arange(T, device=device))   # (T, C)
        x       = tok_emb + pos_emb                                                # (B, T, C)
        x       = self.blocks(x)                                                   # (B, T, C)
        logits  = self.lm_head(x)                                                  # (B, T, vocab_size)

        loss = None
        if targets is not None:
            B, T, C = logits.shape
            logits  = logits.view(B * T, C)
            targets = targets.view(B * T)
            loss    = F.cross_entropy(logits, targets)

        return logits, loss

    def generate(self, idx, max_new_tokens, temperature=0.8):

        for _ in range(max_new_tokens):
            idx_cond = idx[:, -block_size:]
            logits, _ = self(idx_cond)
            logits = logits[:, -1, :] / temperature 
            probs  = F.softmax(logits, dim=-1)
            idx_next = torch.multinomial(probs, num_samples=1)
            idx = torch.cat((idx, idx_next), dim=1)
        return idx


# ═════════════════════════════════════════════════════════════════════════════
#  Training
# ═════════════════════════════════════════════════════════════════════════════
if __name__ == '__main__':

    torch.manual_seed(1337)

    # ── Load dataset ──────────────────────────────────────────────────────────
    DATA_FILE = 'input_movie.txt'
    print(f"Loading dataset from '{DATA_FILE}'...")
    if not __import__('os').path.exists(DATA_FILE):
        raise FileNotFoundError(
            f"'{DATA_FILE}' not found. Run prepare_data.py first!"
        )
    with open(DATA_FILE, 'r', encoding='utf-8') as f:
        text = f.read()

    # ── Vocabulary ────────────────────────────────────────────────────────────
    chars      = sorted(list(set(text)))
    vocab_size = len(chars)
    print(f"Vocabulary size: {vocab_size} characters")

    # Save vocab so app.py can load it without re-reading the dataset
    with open('vocab.pkl', 'wb') as f:
        pickle.dump(chars, f)
    print("Vocabulary saved to vocab.pkl")

    stoi  = {ch: i for i, ch in enumerate(chars)}
    itos  = {i: ch for i, ch in enumerate(chars)}
    encode = lambda s: [stoi[c] for c in s]
    decode = lambda l: ''.join([itos[i] for i in l])

    # ── Train / val split ─────────────────────────────────────────────────────
    data       = torch.tensor(encode(text), dtype=torch.long)
    n          = int(0.9 * len(data))
    train_data = data[:n]
    val_data   = data[n:]

    def get_batch(split):
        d  = train_data if split == 'train' else val_data
        ix = torch.randint(len(d) - block_size, (batch_size,))
        x  = torch.stack([d[i:i + block_size] for i in ix])
        y  = torch.stack([d[i + 1:i + block_size + 1] for i in ix])
        return x.to(device), y.to(device)

    @torch.no_grad()
    def estimate_loss():
        out = {}
        model.eval()
        for split in ['train', 'val']:
            losses = torch.zeros(eval_iters)
            for k in range(eval_iters):
                X, Y = get_batch(split)
                _, loss = model(X, Y)
                losses[k] = loss.item()
            out[split] = losses.mean()
        model.train()
        return out

    # ── Build & train model ───────────────────────────────────────────────────
    print(f"\nUsing device: {device}")
    model = BigramLanguageModel(vocab_size).to(device)
    n_params = sum(p.numel() for p in model.parameters()) / 1e6
    print(f"Model parameters: {n_params:.1f} M")

    optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate)

    print(f"\nTraining for {max_iters} iterations...")
    for iter in range(max_iters):
        if iter % eval_interval == 0:
            losses = estimate_loss()
            print(f"step {iter:5d}: train loss {losses['train']:.4f} | val loss {losses['val']:.4f}", flush=True)

        xb, yb = get_batch('train')
        logits, loss = model(xb, yb)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()

    # ── Save weights ─────────────────────────────────────────────────────────
    torch.save(model.state_dict(), 'mein_modell_gewichte.pth')
    print("\nModel weights saved to mein_modell_gewichte.pth")

    # ── Quick generation test ─────────────────────────────────────────────────
    print("\n--- Sample generation (temperature=0.8) ---")
    context = torch.zeros((1, 1), dtype=torch.long, device=device)
    generated = model.generate(context, max_new_tokens=300, temperature=0.8)[0].tolist()
    sample = decode(generated)

    with open('antwort_chatbot.txt', 'w', encoding='utf-8') as f:
        f.write(sample)
    print(sample)
    print("\nTraining complete! Run: python app.py")
