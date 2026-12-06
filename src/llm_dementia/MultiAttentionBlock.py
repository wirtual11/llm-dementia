import torch
from torch import nn

from .AttentionBlock import AttentionBlock


class MultiAttentionBlock(nn.Module):

    def __init__(self, embedding_dim, num_heads, context_size):
        """
        Initializes the MultiAttentionBlock layer.

        """
        super().__init__()

        # Checking number of heads
        head_dim = embedding_dim // num_heads
        assert head_dim * num_heads == embedding_dim, "Embedding dimension must be divisible by number of heads"

        self.attention = nn.ModuleList(modules=[AttentionBlock(embedding_dim, context_size, head_dim=head_dim) for _ in range(num_heads)])
        self.linear = nn.Linear(in_features=embedding_dim, out_features=embedding_dim)
    
    def forward(self, x):
        """
        Forward pass of the MultiAttentionBlock layer.

        """
        out = torch.cat(tensors=[attention(x) for attention in self.attention], dim=-1)
        return self.linear(out)