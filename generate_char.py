#%%
import torch
torch.backends.mkldnn.enabled = False
from model import CharLSTM

checkpoint = torch.load("model.pt", map_location="cpu")
chars = checkpoint["chars"]
char_to_id = {c: i for i, c in enumerate(chars)}

model = CharLSTM(len(chars))
model.load_state_dict(checkpoint["model"])
model.eval()


def generate(start, length=300, temperature=0.4):
    ids = [char_to_id[c] for c in start if c in char_to_id]
    if not ids:
        ids = [char_to_id[" "]]
    x = torch.tensor([[char_to_id["\n"]] + ids])
    state = None
    result = start

    with torch.no_grad():
        for _ in range(length):
            logits, state = model(x, state)
            probs = torch.softmax(logits[0, -1] / temperature, dim=0)
            next_id = torch.multinomial(probs, 1).item()
            if chars[next_id] == "\n":
                break
            result += chars[next_id]
            x = torch.tensor([[next_id]])
    end = max(result.rfind(mark) for mark in ".!?")
    if end > len(start):
        result = result[:end + 1]
    return result


while True:
    start = input("\nStart of a review (or 'quit'): ")
    if start == "quit":
        break
    print(generate(start))