from torch import nn


class Embedding(nn.Module):
    def __init__(self, vocab_size, embedding_dim):
        """
        Initializes the Embedding layer with Positional Encoding.
        """
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embedding_dim)
        self.pe = nn.Embedding(vocab_size, embedding_dim)

    def forward(self, x):
        """
        Forward pass of the Embedding layer.
        """
        
        word_emb = self.embedding(x)
        word_pe = self.pe(x)
        return word_emb + word_pe