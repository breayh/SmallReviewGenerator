# Simple Review Generator

A small language model, written in Python and PyTorch, that learns from Amazon reviews and continues a review you start. It uses an LSTM model implemented by hand instead of `nn.LSTM`.

## Example
<img width="1009" height="69" alt="image" src="https://github.com/user-attachments/assets/186b0dd9-70c5-41bc-b8d4-57ecee2f18e1" />


## General Information - Word-level model

- **Dataset:** [Amazon Reviews Dataset](https://www.kaggle.com/datasets/dongrelaxman/amazon-reviews-dataset) from Kaggle, downloaded automatically with `kagglehub`. The review text and review title are used.
- **Vocabulary:** the 20,000 most common tokens (lowercased words and punctuation, with `<eos>` marking the end of each review), plus `<unknown>`.
- **Model:** 64-dim embedding, two LSTM layers with 256 hidden units, linear output (about 7.3M parameters with a full vocabulary)
- **Training:** 8,000 steps, batch size 64, sequence length 100

## Files

- `model.py`: the network (embedding, 2-layer LSTM, linear output)
- `train_word.py`: trains the model on full words
- `generate_word.py`: continues the text that is typed (the prompt)
- `train_char.py`: trains the model on characters
- `generate_char.py`: generates the text after a prompt 

## Limitations

There is no validation split, so the reported loss is training loss on single batches. Moreover, word-level generation keeps only unaccented English words and basic punctuation, so it never writes numbers.
This is a learning project; the output can be repetitive or nonsensical to some extent.


## Experiments: Character-level vs. word-level

I wanted to see the difference between generating text from a model trained on characters vs words. Both use the same model class in `model.py`.

### Model Comparison

| | Character-level | Word-level |
|---|---|---|
| Predicts | next character | next word or punctuation mark |
| Vocabulary | every unique character | 20,000 tokens + `<unknown>` |
| Training text | review texts | review texts and titles |
| Sequence length | 200 characters | 100 tokens |
| Steps | 10,000 | 8,000 |
| Learning rate | 0.003 | 0.002 |

### Output Comparison 

The prompt: "my order"

**Character-level trained model:**
```text
my order was sent me to find out so I canceled my account and it was so they said they could not be tried to contact them and they will contact Amazon and they sent me a trustpilot to see if they would have to contact them and the prices with the product and the box is a joke and he was so same and provide 
```

**Word-level trained model:**
```text
My order has been cancelled and I got a refund. I contacted Amazon customer service and my bank had been hacked and I have a bank account and I am still waiting. I have lost a long time this year and have been charged for an item. I will never recommend Amazon.
```

### Comparison results

The word-level model wrote clearer sentences and was easier to follow. The character-level model learned to spell mostly real words from single characters, but lost the thread within its one long sentence. This is one sample from each, and the settings differ, so it is not a controlled comparison.
