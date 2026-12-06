from torch import nn


class FeedForward(nn.Module):

    def __init__(self, embedding_dim, ff_dim):
        """
        Initializes the feed forward layer.

        """
        super().__init__()
        self.linear_1 = nn.Linear(embedding_dim, ff_dim)
        self.relu = nn.ReLU()
        self.linear_2 = nn.Linear(ff_dim, embedding_dim)


    def forward(self, x):
        """
        Forward pass of the feed forward layer.

        """
        x = self.linear_1(x)
        x = self.relu(x)
        x = self.linear_2(x)
        return x