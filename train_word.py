import glob, re, kagglehub, torch
import pandas as pd
import torch.nn as nn
from collections import Counter
from model import CharLSTM

path = kagglehub.dataset_download("dongrelaxman/amazon-reviews-dataset")
df = pd.read_csv(glob.glob(f"{path}/*.csv")[0], engine="python", on_bad_lines="skip")


reviews = list(df["Review Text"].dropna().astype(str)) + list(df["Review Title"].dropna().astype(str))
tokens = []
for r in reviews:
    tokens += re.findall(r"\w+(?:['’]\w+)*|[^\w\s]", r.lower()) + ["<eos>"]

words = ["<unknown>"] + [w for w, _ in Counter(tokens).most_common(20000)]
word_to_id = {w: i for i, w in enumerate(words)}
data = torch.tensor([word_to_id.get(w, 0) for w in tokens])
print(f"{len(data)} tokens, {len(words)} in vocabulary")

device = "mps" if torch.backends.mps.is_available() else "cpu"
model = CharLSTM(len(words)).to(device)
print(sum(p.numel() for p in model.parameters()))
optimizer = torch.optim.Adam(model.parameters(), lr=0.002)
loss_fn = nn.CrossEntropyLoss()

SEQ_LEN = 100

for step in range(1, 8001):
    starts = torch.randint(0, len(data) - SEQ_LEN - 1, (64,))
    x = torch.stack([data[s:s + SEQ_LEN] for s in starts]).to(device)
    y = torch.stack([data[s + 1:s + SEQ_LEN + 1] for s in starts]).to(device)
    logits, _ = model(x)
    loss = loss_fn(logits.reshape(-1, len(words)), y.reshape(-1))
    optimizer.zero_grad()
    loss.backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
    optimizer.step()
    if step % 100 == 0:
        print(f"step {step}  loss {loss.item():.3f}")
        torch.save({"model": model.state_dict(), "words": words}, "model_words.pt")