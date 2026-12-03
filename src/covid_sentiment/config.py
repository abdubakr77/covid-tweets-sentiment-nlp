import os

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

DATA_DIR = os.path.join(ROOT_DIR, "data")
RAW_DIR = os.path.join(DATA_DIR, "raw")
PROCESSED_DIR = os.path.join(DATA_DIR, "processed")
MODELS_DIR = os.path.join(ROOT_DIR, "models")
FIGURES_DIR = os.path.join(ROOT_DIR, "results", "figures")
METRICS_DIR = os.path.join(ROOT_DIR, "results", "metrics")

TRAIN_FILE = os.path.join(RAW_DIR, "Corona_NLP_train.csv")
TEST_FILE = os.path.join(RAW_DIR, "Corona_NLP_test.csv")
ENCODING = "latin-1"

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
