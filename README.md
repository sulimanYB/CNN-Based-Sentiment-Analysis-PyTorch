# CNN-Based Sentiment Analysis with PyTorch

Binary sentiment classification of Amazon customer reviews using
trainable word embeddings and a 1D convolutional neural network
implemented in PyTorch.

## Dataset

The dataset contains 10,000 Amazon reviews:

- Negative reviews: 5,097
- Positive reviews: 4,903

The dataset is divided using stratified sampling:

| Dataset | Reviews |
|---|---:|
| Training | 6,400 |
| Validation | 1,600 |
| Test | 2,000 |

The same held-out test set as the previous sentiment analysis
projects is reproduced using identical splitting parameters
to enable consistent model comparison.

## Methodology

- Word-level tokenisation and vocabulary construction.
- Text encoding, padding and truncation.
- Trainable word embeddings and 1D convolution.
- Model training with validation and early stopping.
- Performance evaluation and error analysis.

The vocabulary and maximum sequence length are determined
using the training data only.

## Model Architecture

| Layer | Configuration |
|---|---|
| Embedding | 25,143 words, 100 dimensions |
| Conv1d | 64 filters, kernel size 3 |
| Activation | ReLU |
| Pooling | Global max pooling |
| Dropout | 0.5 |
| Linear | Single output logit |

Training configuration:

- Optimiser: Adam
- Loss function: BCEWithLogitsLoss
- Learning rate: 0.001
- Batch size: 32
- Early stopping patience: 5
- Hardware: NVIDIA RTX 3060 (12 GB)

## Results

| Metric | Test Performance |
|---|---:|
| Accuracy | 83.15% |
| Macro Precision | 0.8318 |
| Macro Recall | 0.8312 |
| Macro F1-score | 0.8313 |

### Learning Curves

![Learning Curves](results/learning_curves.png)

The lowest validation loss was achieved at epoch 9.
Early stopping terminated training at epoch 14.

### Confusion Matrix

![Confusion Matrix](results/confusion_matrix.png)

### Error Analysis

Misclassified examples suggest limitations in handling
mixed sentiment and broader textual context.
Some errors may also be attributed to dataset label noise.

## Repository Structure

```text
CNN-Based-Sentiment-Analysis-PyTorch/
├── data/
├── notebooks/
│   └── 01_cnn_sentiment_analysis.ipynb
├── src/
│   ├── __init__.py
│   ├── model.py
│   └── preprocessing.py
├── models/
│   ├── cnn_sentiment.pt
│   ├── vocabulary.json
│   └── config.json
├── results/
│   ├── learning_curves.png
│   └── confusion_matrix.png
├── verify_model.py
├── requirements.txt
├── .gitignore
└── README.md
```

## Installation

Create a dedicated Conda environment:

```powershell
conda create -n cnn-sentiment python=3.11 -y
conda activate cnn-sentiment
```

Install dependencies:

```powershell
python -m pip install -r requirements.txt
```

The requirements use PyTorch with CUDA 12.8.

For CPU-only environments, replace the PyTorch requirement
with the CPU-compatible version.

## Usage

1. Place `amazon_reviews_sample.csv` in the `data/` directory.
2. Open the project in VS Code.
3. Select the `cnn-sentiment` Python environment.
4. Run `notebooks/01_cnn_sentiment_analysis.ipynb`.

The dataset and trained model weights are excluded from
version control.

## Model Reusability

The trained weights, vocabulary and model configuration are
saved in the `models/` directory.

The reusable model and preprocessing functions in `src/`
allow inference without retraining.

After training, run the following from the project root:

```powershell
python verify_model.py
```

Verification confirmed that the reloaded model reproduced
identical test predictions and an accuracy of 83.15%.

## Technologies

Python, PyTorch, CUDA, NumPy, pandas, scikit-learn,
Matplotlib, Jupyter and VS Code.