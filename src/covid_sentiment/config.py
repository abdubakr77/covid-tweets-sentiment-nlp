import os

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

RAW_DIR = os.path.join(ROOT_DIR, "data", "raw")
PROCESSED_DIR = os.path.join(ROOT_DIR, "data", "processed")
MODELS_DIR = os.path.join(ROOT_DIR, "models")
FIGURES_DIR = os.path.join(ROOT_DIR, "results", "figures")
METRICS_DIR = os.path.join(ROOT_DIR, "results", "metrics")

# Pretrained word vectors of notebook 05, saved as gensim KeyedVectors (models/ is git-ignored)
GLOVE_FILE = os.path.join(MODELS_DIR, "glove", "glove-twitter-200.model")
FASTTEXT_FILE = os.path.join(MODELS_DIR, "fasttext", "fasttext-wiki-news-subwords-300.model")

TRAIN_FILE = os.path.join(RAW_DIR, "Corona_NLP_train.csv")
TEST_FILE = os.path.join(RAW_DIR, "Corona_NLP_test.csv")

# Processed splits written by 02_data_preparation and read by every model notebook
PROCESSED_TRAIN_FILE = os.path.join(PROCESSED_DIR, "train.csv")
PROCESSED_VAL_FILE = os.path.join(PROCESSED_DIR, "val.csv")
PROCESSED_TEST_FILE = os.path.join(PROCESSED_DIR, "test.csv")
# Share of the training tweets kept apart as the validation set
VAL_SIZE = 0.2
ENCODING = "latin-1"
# Broken pieces in the text are UTF-8 bytes that were read as latin-1
DECODING = "utf-8"

TEXT_COL = "OriginalTweet"

# Original 5 classes in the Kaggle files
SENTIMENT_COL = "Sentiment"
SENTIMENTS = [
    "Extremely Negative",
    "Negative",
    "Neutral",
    "Positive",
    "Extremely Positive",
]

# Project target: good / bad. Neutral is not mapped and is dropped.
TARGET_COL = "label"
LABEL_MAP = {
    "Extremely Negative": "bad",
    "Negative": "bad",
    "Positive": "good",
    "Extremely Positive": "good",
}
LABELS = ["bad", "good"]
LABEL2ID = {label: i for i, label in enumerate(LABELS)}
ID2LABEL = {i: label for i, label in enumerate(LABELS)}

SEED = 42
