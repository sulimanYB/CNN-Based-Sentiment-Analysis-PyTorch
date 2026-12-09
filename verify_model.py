# Verify that the saved CNN can be loaded without retraining

import json
import torch

from src.model import SentimentCNN
from src.preprocessing import encode, pad_sequence

# Load vocabulary and configuration
with open("models/vocabulary.json") as f:
    vocab = json.load(f)

with open("models/config.json") as f:
    config = json.load(f)

# Reconstruct the model and load the trained weights
model = SentimentCNN(
    vocab_size=config["vocab_size"],
    embedding_dim=config["embedding_dim"],
    num_filters=config["num_filters"]
)

model.load_state_dict(
    torch.load("models/cnn_sentiment.pt", map_location="cpu", weights_only=True)
)

model.eval()

# Test inference on two example reviews
reviews = [
    "Excellent product. I would highly recommend it.",
    "Terrible product. A complete waste of money."
]

with torch.no_grad():
    for review in reviews:
        sequence = pad_sequence(encode(review, vocab), config["max_len"])
        inputs = torch.tensor([sequence], dtype=torch.long)

        probability = torch.sigmoid(model(inputs)).item()
        prediction = "Positive" if probability > 0.5 else "Negative"

        print(f"Review: {review}")
        print(f"Prediction: {prediction}")
        print(f"Positive probability: {probability:.4f}\n")