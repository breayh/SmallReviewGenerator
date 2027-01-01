#%%
import torch
import torch.nn as nn


class LSTMCell(nn.Module):
   # def __init__(self, vocab_size):
        # super().__init__()
        # self.embedding = nn.Embedding(vocab_size, 64)
        # self.lstm = nn.LSTM(64, 256, num_layers=2, batch_first=True)
        # self.output = nn.Linear(256, vocab_size)

    # def forward(self, x, state=None):
        # x = self.embedding(x)
        # x, state = self.lstm(x, state)
        # return self.output(x), state

       def __init__(self, input_size, hidden_size):
           super().__init__()
           self.gates = nn.Linear(input_size + hidden_size, 4 * hidden_size)

       def forward(self, x, h, c):
           combined = torch.cat([x, h], dim=1)
           i, f, g, o = self.gates(combined).chunk(4, dim=1)

           i = torch.sigmoid(i)  # input gate: how much new info to store
           f = torch.sigmoid(f)  # forget gate: how much old memory to keep
           g = torch.tanh(g)  # candidate: the new info itself
           o = torch.sigmoid(o)  # output gate: how much memory to show

           c = f * c + i * g  # update the memory
           h = o * torch.tanh(c)
           return h, c

class CharLSTM(nn.Module):

       def __init__(self, vocab_size, hidden_size=256):
           super().__init__()
           self.hidden_size = hidden_size
           self.embedding = nn.Embedding(vocab_size, 64)
           self.layers = nn.ModuleList([
               LSTMCell(64, hidden_size),
               LSTMCell(hidden_size, hidden_size),
           ])
           self.output = nn.Linear(hidden_size, vocab_size)

       def forward(self, x, state=None):
           x = self.embedding(x)
           batch, length, _ = x.shape

           if state is None:
               zeros = torch.zeros(batch, self.hidden_size, device=x.device)
               state = [(zeros, zeros) for _ in self.layers]

           outputs = []
           for t in range(length):
               inp = x[:, t]
               new_state = []
               for layer, (h, c) in zip(self.layers, state):
                   h, c = layer(inp, h, c)
                   new_state.append((h, c))
                   inp = h
               state = new_state
               outputs.append(inp)

           out = torch.stack(outputs, dim=1)
           return self.output(out), state