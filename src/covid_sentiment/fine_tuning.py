"""Fine-tuning of a pretrained Transformer on good / bad: the model, the batches, the training and the prediction."""
import time

import pandas as pd
import torch
from sentence_transformers import SentenceTransformer
from sentence_transformers.util import batch_to_device
from torch import nn
from torch.utils.data import DataLoader
from transformers import get_linear_schedule_with_warmup

from . import config, evaluation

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


def fine_tune(model_name, settings, train_df, val_df=None):
    """Train a TweetClassifier from the pretrained weights and return the model and its history (one row per epoch).

    With val_df the model is scored on it after every epoch, and the weights of the epoch with the best
    macro F1 are put back at the end. Without val_df every epoch is used and the last weights are kept.
    """
    torch.manual_seed(config.SEED)
    model = TweetClassifier(model_name, settings["max_tokens"], settings["dropout"]).to(DEVICE)
    if settings.get("freeze_embeddings"):
        model.encoder[0].auto_model.get_input_embeddings().requires_grad_(False)
    parallel_model = nn.DataParallel(model)  # splits every batch over all the GPUs
    train_loader = make_loader(model.encoder, train_df, settings["batch_size"], shuffle=True)

    steps = len(train_loader) * settings["epochs"]
    optimizer = torch.optim.AdamW([{"params": model.encoder.parameters(), "lr": settings["lr_encoder"]},
                                   {"params": model.head.parameters(), "lr": settings["lr_head"]}], weight_decay=settings["weight_decay"])
    scheduler = get_linear_schedule_with_warmup(optimizer, int(settings["warmup"] * steps), steps)
    loss_function = nn.BCEWithLogitsLoss()
    scaler = torch.amp.GradScaler(DEVICE)

    history, best_f1, best_weights = [], 0, None
    for epoch in range(1, settings["epochs"] + 1):
        start, total_loss, correct = time.time(), 0, 0
        parallel_model.train()
        for step, (tokens, labels) in enumerate(train_loader, 1):
            with torch.autocast(DEVICE, dtype=torch.float16):
                outputs = parallel_model(batch_to_device(tokens, DEVICE))
                loss = loss_function(outputs, labels.to(DEVICE))
            optimizer.zero_grad()
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)  # back to the real gradients before they are clipped
            nn.utils.clip_grad_norm_(model.parameters(), settings["max_grad_norm"])
            scaler.step(optimizer)
            scaler.update()
            scheduler.step()

            total_loss += loss.item()
            correct += ((outputs > 0).cpu() == (labels == 1)).sum().item()  # output above 0 = probability above 0.5
            if step % 100 == 0:
                print(f"    epoch {epoch} | step {step:4d} of {len(train_loader)} | train loss {total_loss / step:.4f}")

        train_loss, train_accuracy = total_loss / len(train_loader), correct / len(train_loader.dataset)
        history.append({"epoch": epoch, "train_loss": train_loss, "train_accuracy": train_accuracy})
        if val_df is None:
            print(f"epoch {epoch} | {time.time() - start:5.1f}s | train loss {train_loss:.4f} | train accuracy {train_accuracy:.4f}")
            continue

        val_prob = predict(parallel_model, make_loader(model.encoder, val_df, 128))
        val = evaluation.scores(val_df["label_id"], (val_prob >= 0.5).astype(int), val_prob)
        val["loss"] = val.pop("log_loss")  # log loss is another name for the cross entropy, the loss of the training
        history[-1].update({f"val_{name}": value for name, value in val.items()})
        if val["f1_macro"] > best_f1:
            best_f1 = val["f1_macro"]
            best_weights = {name: weight.detach().cpu().clone() for name, weight in model.state_dict().items()}
        print(f"epoch {epoch} | {time.time() - start:5.1f}s | train loss {train_loss:.4f} | val loss {val['loss']:.4f} | "
              f"train accuracy {train_accuracy:.4f} | val accuracy {val['accuracy']:.4f} | val macro F1 {val['f1_macro']:.4f} | val ROC AUC {val['roc_auc']:.4f}")

    if best_weights is not None:
        model.load_state_dict(best_weights)
    return model, pd.DataFrame(history)
