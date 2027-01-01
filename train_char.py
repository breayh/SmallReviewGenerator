# pip install torch pandas kagglehub
import pandas as pd
import torch
import torch.nn as nn

from model import CharLSTM

SEQ_LEN = 200      # characters the model sees at once
BATCH_SIZE = 64    # sequences per training step
STEPS = 10000       # training steps

import glob
import kagglehub

path = kagglehub.dataset_download("dongrelaxman/amazon-reviews-dataset")
csv_file = glob.glob(f"{path}/*.csv")[0]
df = pd.read_csv(csv_file, engine="python", on_bad_lines="skip")
reviews = df["Review Text"].dropna().astype(str)
text = "\n".join(" ".join(r.split()) for r in reviews)

chars = sorted(set(text))
char_to_id = {c: i for i, c in enumerate(chars)}
data = torch.tensor([char_to_id[c] for c in text])
print(f"{len(text)} characters, {len(chars)} unique")

model = CharLSTM(len(chars))
optimizer = torch.optim.Adam(model.parameters(), lr=0.003)
loss_fn = nn.CrossEntropyLoss()


for step in range(1, STEPS + 1):
    starts = torch.randint(0, len(data) - SEQ_LEN - 1, (BATCH_SIZE,))
    x = torch.stack([data[s:s + SEQ_LEN] for s in starts])
    y = torch.stack([data[s + 1:s + SEQ_LEN + 1] for s in starts])

    logits, _ = model(x)
    loss = loss_fn(logits.reshape(-1, len(chars)), y.reshape(-1))

    optimizer.zero_grad()
    loss.backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
    optimizer.step()

    if step % 100 == 0:
        print(f"step {step}/{STEPS}  loss {loss.item():.3f}")
        torch.save({"model": model.state_dict(), "chars": chars}, "model.pt")

print("Saved model.pt")