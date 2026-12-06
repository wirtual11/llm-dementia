import re
from pathlib import Path

import torch
from torch import nn

from .Tokenizer import Tokenizer
from .DecoderLayer import DecoderLayer
from .Embedding import Embedding
from .SpeechReader import SpeechReader

def main() -> None:
    reader = SpeechReader(Path.home() / "Downloads" / "trump_3.6.txt")
    word_pattern = re.compile(r"[^\W\d_]+(?:['’\-][^\W\d_]+)*")
    words = word_pattern.findall(reader.read())
    context_size = 8
    if len(words) <= context_size:
        raise ValueError(f"{reader.path} must contain at least {context_size + 1} words.")

    vocab = Tokenizer.create_vocab(words)
    tokenizer = Tokenizer(vocab)
    tokens = torch.tensor(tokenizer.encode(words))

    windows = tokens.unfold(0, context_size + 1, 1)

    torch.manual_seed(1234)
    width = 16
    model = nn.Sequential(
        Embedding(len(vocab), width),
        DecoderLayer(width, 2, context_size, 4 * width),
        nn.Linear(width, len(vocab)),
    )
    optimizer = torch.optim.Adam(model.parameters(), lr=0.01)
    criterion = nn.CrossEntropyLoss()
    for _ in range(100):
        batch = windows[torch.randint(len(windows), (64,))]
        inputs, targets = batch[:, :-1], batch[:, 1:]
        optimizer.zero_grad()
        logits = model(inputs)
        loss = criterion(logits.flatten(0, 1), targets.reshape(-1))
        loss.backward()
        optimizer.step()

    prompt = word_pattern.findall(input("Enter text: "))
    while not prompt:
        prompt = word_pattern.findall(input("Enter at least one word: "))

    context = torch.tensor([tokenizer.encode(prompt[-context_size:])])
    model.eval()

    with torch.inference_mode():
        scores = model(context)[0, -1]
        scores[vocab["<unk>"]] = -torch.inf
        next_id = scores.argmax().item()

    print(f"Next word: {tokenizer.decode([next_id])}")
