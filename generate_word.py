import re, torch
torch.backends.mkldnn.enabled = False
from model import CharLSTM

checkpoint = torch.load("model_words.pt", map_location="cpu")
words = checkpoint["words"]
allowed = re.compile(r"[a-z]+(?:['’][a-z]+)*|[.,!?]|<eos>")
banned = [i for i, w in enumerate(words) if not allowed.fullmatch(w)]
word_to_id = {w: i for i, w in enumerate(words)}
model = CharLSTM(len(words))
model.load_state_dict(checkpoint["model"])
model.eval()

while True:
    start = input("\nStart of a review (or 'quit'): ")
    if start == "quit":
        break
    result = re.findall(r"\w+(?:['’]\w+)*|[^\w\s]", start.lower())
    x = torch.tensor([[word_to_id["<eos>"]] + [word_to_id.get(w, 0) for w in result]])
    state = None
    with torch.no_grad():
        for _ in range(80):
            logits, state = model(x, state)
            logits[0, -1, banned] = float("-inf")
            probs = torch.softmax(logits[0, -1] / 0.6, dim=0)
            top_probs, top_ids = torch.topk(probs, 20)
            next_id = top_ids[torch.multinomial(top_probs, 1)].item()
            if words[next_id] == "<eos>":
                break
            result.append(words[next_id])
            x = torch.tensor([[next_id]])
    text = re.sub(r" ([.,!?;:])", r"\1", " ".join(result))
    end = max(text.rfind(mark) for mark in ".!?")
    if end > 0:
        text = text[:end + 1]
    text = re.sub(r"(^|[.!?]\s+)([a-z])", lambda m: m.group(1) + m.group(2).upper(), text)
    text = re.sub(r"\bi\b", "I", text)
    for name in ["amazon", "prime"]:
        text = re.sub(rf"\b{name}\b", name.capitalize(), text)
    print(text)