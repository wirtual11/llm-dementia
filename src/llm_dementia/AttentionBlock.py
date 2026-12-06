import torch
from torch import nn
from torch.nn import functional as F

class AttentionBlock(nn.Module):

    def __init__(self, embedding_dim, context_size, head_dim=None):
        """
        Initializes the AttentionBlock layer.

        """
        super().__init__()
        if head_dim is None:
            head_dim = embedding_dim
        self.query = nn.Linear(embedding_dim, head_dim, bias=False)
        self.key = nn.Linear(embedding_dim, head_dim, bias=False)
        self.value = nn.Linear(embedding_dim, head_dim, bias=False)

        ones = torch.ones(size=[context_size, context_size], dtype=torch.float)
        self.register_buffer(name="mask", tensor=torch.tril(input=ones)) # Triangular matrix
    
    def forward(self, x):
        """
        Forward pass of the AttentionBlock layer.

        """
        T = x.size(1)

        query = self.query(x)
        key = self.key(x)
        value = self.value(x)

        qk = query @ key.transpose(-2, -1) * query.size(-1)**-0.5
        attention = qk.masked_fill(self.mask[:T,:T] == 0, float("-inf"))
        attention = F.softmax(input=attention, dim=-1)

        out = attention @ value
        return out