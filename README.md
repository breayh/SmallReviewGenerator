# Simple Review Generator

A small character-level LSTM, written in Python and PyTorch, that generates review-like text. It learns to predict the next character from Amazon reviews.

## Data

[Amazon Reviews Dataset](https://www.kaggle.com/datasets/dongrelaxman/amazon-reviews-dataset) from Kaggle, downloaded automatically with `kagglehub`. The first 1,000,000 characters of the review text are used.

## Files

- `model.py`: the network (embedding, 2-layer LSTM, linear output)
- `train.py`: loads the data, trains the model
- `generate.py`: continues the text that is typed (the prompt)


## Results

After 5000 training steps the loss was around 1.114. Two samples, both starting with `my new bed`:

An earlier run:

> my new bed off they could get a refund the driver down that they cancel it didn’t receive the product the driver arrived it or the product the last time of the complaint with prime company is talking my card straight how to order was who get a month with a company they don't want to get my online I can be told

The final model:

> my new bed in the problem is confirmed the item now they were not sent a delivery date.  I can take my first time that they have to subscription).

## Limitations

The model produces mostly real words and familiar phrases, but it does not understand them, so the meaning often drifts. The sentences, or pars of them, do make sense to some extend and their meaning can be understood.
