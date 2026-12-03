# COVID-19 Tweets Sentiment Classification (NLP)

End-to-end NLP pipeline that classifies COVID-19 tweets as good or bad: text cleaning, stop words, stemming and lemmatization, handcrafted features, TF-IDF, pretrained word embeddings (GloVe, FastText), Doc2Vec and fine-tuned Transformers, with a full model comparison.

> Status: project structure ready. Notebooks are filled in one by one, starting with EDA.

## Dataset

[Coronavirus tweets NLP - Text Classification](https://www.kaggle.com/datasets/datatattle/covid-19-nlp-text-classification) (Kaggle).

| File | Rows | Use |
|---|---|---|
| `Corona_NLP_train.csv` | 41,157 | train + validation |
| `Corona_NLP_test.csv` | 3,798 | final test only |

English tweets from 16 March to 14 April 2020 (first lockdown weeks), mostly about supermarkets, panic buying and prices.

| Column | Meaning |
|---|---|
| `OriginalTweet` | tweet text (input) |
| `Sentiment` | original label, 5 classes (mapped to good / bad) |
| `Location` | free text, about 21% missing |
| `TweetAt` | date (dd-mm-yyyy) |
| `UserName`, `ScreenName` | anonymized ids, not used |

The files have 5 classes (Extremely Negative, Negative, Neutral, Positive, Extremely Positive). This project predicts **good** (Positive, Extremely Positive) vs **bad** (Negative, Extremely Negative); Neutral tweets are dropped. That leaves 33,444 train tweets (54% good) and 3,179 test tweets (49% good).

The CSV files are read with `encoding="latin-1"`. About 18% of train tweets contain broken characters (for example `Â\x92` instead of an apostrophe), which data preparation fixes.

## Pipeline

| # | Notebook | What it does |
|---|---|---|
| 01 | [EDA](notebooks/01_eda.ipynb) | good / bad labels, tweet length, finds and extracts text patterns (URLs, mentions, hashtags and their words, broken text, symbols, digits, letter case), frequent words, dates, locations |
| 02 | [Data preparation](notebooks/02_data_preparation.ipynb) | good / bad labels, step-by-step text cleaning (line breaks, URLs, HTML, broken text, hashtag splitting, `USER` for mentions, times, `?`, symbols), stop words, stemming vs lemmatization, splits |
| 03 | [Handcrafted features](notebooks/03_handcrafted_features.ipynb) | length, counts of links, mentions, hashtags, digits, punctuation + classic ML |
| 04 | [BoW and TF-IDF](notebooks/04_bow_tfidf.ipynb) | Bag of Words and TF-IDF (word and char n-grams) + Logistic Regression, Linear SVM, Naive Bayes |
| 05 | [Word and document embeddings](notebooks/05_word_embeddings.ipynb) | pretrained GloVe and FastText (tweet vector = mean of word vectors) and Doc2Vec trained on the training tweets, all + classic ML |
| 06 | [Transformers](notebooks/06_transformers.ipynb) | fine-tuning pretrained Transformer models (model choice open) |
| 07 | [Results comparison](notebooks/07_results_comparison.ipynb) | one table and plots for every model on the same test set |

Every model is evaluated on the same split with the same metrics (accuracy, F1, classification report, confusion matrix), saved to `results/metrics/`.

## Repository layout

```
.
├── README.md
├── LICENSE
├── requirements.txt
├── pyproject.toml             makes src/covid_sentiment installable (pip install -e .)
├── data/
│   ├── raw/                   original Kaggle CSV files (not committed)
│   └── processed/             cleaned splits from notebook 02 (not committed)
├── notebooks/                 01_eda ... 07_results_comparison
├── src/covid_sentiment/       config, text_stats (patterns), cleaning (one function per step), hashtags (word segmentation), plots
├── models/                    saved models (not committed)
└── results/
    ├── figures/               plots from every notebook
    └── metrics/               one metrics file per model
```

## Setup

```bash
git clone https://github.com/abdubakr77/covid-tweets-sentiment-nlp.git
cd covid-tweets-sentiment-nlp
pip install -r requirements.txt
pip install -e .
```

Put `Corona_NLP_train.csv` and `Corona_NLP_test.csv` from Kaggle in `data/raw/`. Models are trained on Kaggle.

## Author

Abdullah Bakr
