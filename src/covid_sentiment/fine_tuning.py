"""Fine-tuning of a pretrained Transformer on good / bad: the model, the batches, the training and the prediction."""
import torch
from sentence_transformers import SentenceTransformer
from sentence_transformers.util import batch_to_device
from torch import nn
from torch.utils.data import DataLoader

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
TEXT = "clean_text"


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


def make_loader(encoder, df, batch_size, shuffle=False):
    """Batches of (tokens, labels). A batch is tokenized when it is needed and padded to its own longest tweet."""
    def collate(rows):
        texts, labels = zip(*rows)
        tokens = dict(encoder.preprocess(list(texts)))  # a plain dict, DataParallel cannot split the tokenizer's own type
        return tokens, torch.tensor(labels, dtype=torch.float32)

    return DataLoader(list(zip(df[TEXT], df["label_id"])), batch_size=batch_size, shuffle=shuffle, collate_fn=collate)


@torch.no_grad()
def predict(model, loader):
    """Probability of good for every tweet of the loader."""
    model.eval()
    with torch.autocast(DEVICE, dtype=torch.float16):
        outputs = [model(batch_to_device(tokens, DEVICE)) for tokens, _ in loader]
    return torch.sigmoid(torch.cat(outputs).float()).cpu().numpy()
