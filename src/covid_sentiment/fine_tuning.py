"""Fine-tuning of a pretrained Transformer on good / bad: the model, the batches, the training and the prediction."""
import torch
from sentence_transformers import SentenceTransformer
from torch import nn

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


class TweetClassifier(nn.Module):
    """Transformer, its own pooling, dropout and one linear layer. A sigmoid turns the output into the probability of good."""

    def __init__(self, model_name, max_tokens, dropout):
        super().__init__()
        self.encoder = SentenceTransformer(model_name, device=DEVICE, model_kwargs={"dtype": torch.float32})
        self.encoder.max_seq_length = max_tokens
        self.dropout = nn.Dropout(dropout)
        self.head = nn.Linear(self.encoder.get_embedding_dimension(), 1)

    def forward(self, tokens):
        tokens = self.encoder[0](tokens)                       # one vector per token
        tweet = self.encoder[1](tokens)["sentence_embedding"]  # pooling: one vector per tweet
        return self.head(self.dropout(tweet)).squeeze(-1)
