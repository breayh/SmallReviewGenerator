#%%
import torch.nn as nn


class CharLSTM(nn.Module):
    def __init__(self, vocab_size):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, 64)
        self.lstm = nn.LSTM(64, 256, num_layers=2, batch_first=True)
        self.output = nn.Linear(256, vocab_size)

    def forward(self, x, state=None):
        x = self.embedding(x)
        x, state = self.lstm(x, state)
        return self.output(x), state