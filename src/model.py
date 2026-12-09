# Define the CNN sentiment classification model

import torch.nn as nn


class SentimentCNN(nn.Module):
    def __init__(self, vocab_size, embedding_dim=100, num_filters=64):
        super().__init__()

        self.embedding = nn.Embedding(vocab_size, embedding_dim, padding_idx=0)
        self.conv = nn.Conv1d(embedding_dim, num_filters, kernel_size=3, padding=1)
        self.relu = nn.ReLU()
        self.pool = nn.AdaptiveMaxPool1d(1)
        self.dropout = nn.Dropout(0.5)
        self.fc = nn.Linear(num_filters, 1)

    def forward(self, x):
        x = self.embedding(x)
        x = x.permute(0, 2, 1)  # Rearrange dimensions for Conv1d
        x = self.relu(self.conv(x))
        x = self.pool(x).squeeze(2)
        x = self.dropout(x)
        x = self.fc(x).squeeze(1)

        return x