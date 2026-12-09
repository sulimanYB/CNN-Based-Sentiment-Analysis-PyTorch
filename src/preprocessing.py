# Define text preprocessing functions for CNN inference

import re


def tokenize(text):
    # Convert to lowercase and extract words
    return re.findall(r"\b\w+\b", text.lower())


def encode(text, vocab):
    # Convert words to indices, using 1 for unknown words
    return [vocab.get(word, 1) for word in tokenize(text)]


def pad_sequence(sequence, max_len):
    # Truncate longer sequences and pad shorter sequences with zeros
    sequence = sequence[:max_len]
    return sequence + [0] * (max_len - len(sequence))