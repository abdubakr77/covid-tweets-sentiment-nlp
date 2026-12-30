# COVID-19 Tweets Sentiment Classification (NLP)

![Panic or thanks? Macro F1 on test: handcrafted counts 0.748, GloVe 0.765, TF-IDF 0.850, fine-tuned MiniLM 0.899, fine-tuned Qwen3 0.908](assets/cover.png)

End-to-end NLP pipeline that classifies COVID-19 tweets as good or bad: text cleaning, stop words, stemming and lemmatization, handcrafted features, TF-IDF, pretrained word embeddings (GloVe, FastText), Doc2Vec and fine-tuned Transformers, with a full model comparison.

## Results

| Model | Notebook | Macro F1 (validation) | Macro F1 (test) | Accuracy (test) |
|---|---|---|---|---|
| **Qwen3-Embedding-0.6B, fine-tuned** | 06 | **0.928** | **0.908** | **0.908** |
| all-MiniLM-L6-v2, fine-tuned | 06 | 0.913 | 0.899 | 0.899 |
| Linear SVM on TF-IDF word + char | 04 | 0.865 | 0.850 | 0.850 |
| LightGBM on GloVe | 05 | 0.804 | 0.765 | 0.765 |
| LightGBM on 25 handcrafted counts | 03 | 0.769 | 0.748 | 0.748 |

The models were chosen on validation, trained again on train + validation, and scored once on the 3,179 test tweets. In 04 a tuned LightGBM is higher on validation (0.878) but has no test score, so the Linear SVM stands for that notebook.

![Best model of each feature set](results/figures/results_feature_sets.png)

- **The features matter more than the classifier**: Logistic Regression, Linear SVM and LightGBM are at most 0.029 apart on the same features, while the feature sets go from 0.743 to 0.878 with LightGBM alone.
- **A pretrained Transformer has to be trained on the labels**: with fixed vectors both are below GloVe, and fine-tuning adds 0.14 to each.
- **MiniLM is the cheap choice**: 26 times smaller than Qwen3 and 0.9 points behind on test. Without a GPU, TF-IDF with a Linear SVM still gives 0.850.

The full comparison and its limits are in [notebook 07](notebooks/07_results_comparison.ipynb).

## Dataset

[Coronavirus tweets NLP - Text Classification](https://www.kaggle.com/datasets/datatattle/covid-19-nlp-text-classification) (Kaggle).

| File | Rows | Dates | Use |
|---|---|---|---|
| `Corona_NLP_train.csv` | 41,157 | 16 March to 14 April 2020 | train + validation |
| `Corona_NLP_test.csv` | 3,798 | 2 to 16 March 2020 | final test only |

English tweets from the first lockdown weeks, mostly about supermarkets, panic buying and prices.

| Column | Meaning |
|---|---|
| `OriginalTweet` | tweet text (input) |
| `Sentiment` | original label, 5 classes (mapped to good / bad) |
| `Location` | free text written by the user, about 21% missing |
| `TweetAt` | date (dd-mm-yyyy) |
| `UserName`, `ScreenName` | anonymized ids, not used |

The files have 5 classes (Extremely Negative, Negative, Neutral, Positive, Extremely Positive). This project predicts **good** (Positive, Extremely Positive) vs **bad** (Negative, Extremely Negative); Neutral tweets are dropped. That leaves 33,444 train tweets (54% good) and 3,179 test tweets (49% good).

The CSV files are read with `encoding="latin-1"`.

## What the EDA found

- **The test file is earlier in time** than the training file, and more negative (51% bad against 46%). In the training file the first week is the most negative (49% bad, then 43% to 46%), so the test set measures how a model does on other days.
- **There are no emojis.** They were lost when the file was saved and each one became a `?` (21% of tweets have one), so a `?` is not a reliable question mark.
- **18% of tweets have broken characters**: the text was saved as UTF-8 twice, so `Â\x92` stands for an apostrophe, `Ã©` for `é`.
- **6.9% of tweets lost an apostrophe** (`don t`, `I m`, `it s`), a few write words letter by letter (`M O N D A Y`) or stretch them (`sooo`).
- **Single words already separate the classes**: bad tweets lean to panic, crisis, scams, prices and fear; good tweets to thanks, love, safety and heroes.
- **Location is a weak signal**: users with no location, a place that is not a country, or a known country tweet almost alike, and no country is clearly more negative.
- **0.5% of tweets are posted again** with another link, mention or hashtag.

## Data preparation

Every step is a function in `src/covid_sentiment/cleaning.py` and is shown in notebook 02 with tweets **before and after**. The same functions clean the test tweets.

| Step | What happens |
|---|---|
| Line breaks, URLs, HTML | line breaks become a space, a URL becomes the token `LINK`, `&amp;` and a lonely `amp` are removed |
| Broken text | `Â\x92` becomes `'`, accents are removed (`é` to `e`), dashes, `…` and other non-ASCII characters become a space |
| Lost apostrophes | `don t` to `don't`, `I m` to `I'm` |
| Letter by letter | `M O N D A Y` to `MONDAY`, short forms fixed by hand (`U S` to `US`, `Q A` to `Q and A`) |
| Stretched words | `sooo` to `so`, `pleaseeee` to `please` (abbreviations like `BBB` kept) |
| Hashtags | split into words with wordsegment, taught the words of the training tweets (`#StayHomeSaveLives` to `stay home save lives`) |
| Lowercase, mentions, times | lowercase, a mention becomes the token `USER`, times like `23:31` are removed |
| `?`, `!`, symbols, spaces | `?` removed, `!` kept as a token, other symbols become a space (except inside `don't`, `covid-19`, `2.5`), extra spaces removed |
| Duplicates | training tweets that are the same after cleaning are kept once; copies with both labels are dropped |
| Contractions | written in full with `contractions.fix` (`don't` to `do not`, `u` to `you`), with its wrong slang fixed by hand (`shell`, `imo`) |
| Stop words | a list taken from nltk, without the words that carry feeling (`not`, `no`, `but`, `against`) |
| Lemmatization | WordNet lemmas with the part of speech of each word (chosen over Porter stemming, which gives non-words like `suppli`) |
| Split | 20% of the training tweets become the validation set, stratified by label; the test file stays the test set |

The processed splits are saved to `data/processed/`:

| File | Rows | % bad |
|---|---|---|
| `train.csv` | 26,689 | 46.1 |
| `val.csv` | 6,673 | 46.1 |
| `test.csv` | 3,179 | 51.4 |

| Column | Text | Used by |
|---|---|---|
| `OriginalTweet` | raw tweet | handcrafted features (raw) |
| `clean_text` | cleaned, contractions in full, every word kept | Transformers, word embeddings, handcrafted features (clean) |
| `text_no_stop` | `clean_text` without stop words | the stemming and lemmatization comparison of 02, no model |
| `text_lemma` | `clean_text` lemmatized, without stop words | Bag of Words, TF-IDF |
| `TweetAt`, `label`, `label_id` | date, `good` / `bad`, 0 = bad and 1 = good | |

## Pipeline

| # | Notebook | What it does |
|---|---|---|
| 01 | [EDA](notebooks/01_eda.ipynb) | labels, tweet length, text patterns (URLs, mentions, hashtags, broken text, `?` and `!`, symbols, digits, letter case, other languages, words written letter by letter, lost apostrophes, stretched words), duplicates, frequent words, dates, locations, key findings |
| 02 | [Data preparation](notebooks/02_data_preparation.ipynb) | labels, step-by-step text cleaning, duplicates, contractions, stop words, stemming vs lemmatization, stratified split, saved splits |
| 03 | [Handcrafted features](notebooks/03_handcrafted_features.ipynb) | 25 counts on the raw tweet and the same counts on the clean text (length, symbols, capitals, links, mentions, hashtags, `?` and `!`, covid and Trump words, abusive words, negations, opinion words, short tweets under 10 words), analysis per class, then a majority baseline, Logistic Regression, Decision Tree, Random Forest, XGBoost and LightGBM on both, each tuned with Optuna on validation, then trained again on train + validation and scored on test |
| 04 | [BoW and TF-IDF](notebooks/04_bow_tfidf.ipynb) | four representations of `text_lemma`, each alone: Bag of Words, TF-IDF word (1-2 grams), TF-IDF char (2-5 grams) and TF-IDF word + char, each with a majority baseline, Naive Bayes, Logistic Regression, Ridge Classifier, Linear SVM and LightGBM, tuned with Optuna on validation, trained again on train + validation, scored on test (all except LightGBM) and compared with 03 |
| 05 | [Word and document embeddings](notebooks/05_word_embeddings.ipynb) | pretrained GloVe and FastText (tweet vector = mean, std, median and max of its word vectors) and Doc2Vec trained on the training tweets (PV-DBOW and PV-DM), each with Logistic Regression, Linear SVM and LightGBM tuned with Optuna on validation, the best one trained again on train + validation, scored on test and compared with 03 and 04 |
| 06 | [Transformers](notebooks/06_transformers.ipynb) | all-MiniLM-L6-v2 and Qwen3-Embedding-0.6B: tokens per tweet, their fixed tweet vectors with Logistic Regression, Linear SVM and LightGBM tuned with Optuna, then both fine-tuned on the labels (mixed precision, best epoch by validation macro F1), trained again on train + validation, scored on test and compared with 03, 04 and 05 |
| 07 | [Results comparison](notebooks/07_results_comparison.ipynb) | the best model of each feature set, the features against the classifier, validation against test, the mistakes on test, conclusions and limits. Nothing is trained, it reads `results/metrics/` |

Every model notebook scores its models on the same validation and test splits with the same metrics (accuracy, macro precision, recall and F1, F1 per class, ROC AUC, confusion matrix counts) and saves them to `results/metrics/<notebook>.csv`. The best model of each notebook is chosen on validation and marked in the file (in 04 the best one that has a test score), and 07 compares those.

## Repository layout

```
.
├── README.md
├── LICENSE
├── requirements.txt
├── pyproject.toml             makes src/covid_sentiment installable (pip install -e .)
├── assets/                    cover image of this page
├── data/
│   ├── raw/                   original Kaggle CSV files (not committed)
│   └── processed/             train, val and test splits from notebook 02 (not committed)
├── notebooks/                 01_eda ... 07_results_comparison
├── src/covid_sentiment/
│   ├── config.py              paths, labels, split size, seed
│   ├── text_stats.py          patterns and helpers to find and show them (show_changes, show_examples)
│   ├── cleaning.py            one function per cleaning step, contractions, stop words, lemmatization
│   ├── hashtags.py            hashtag splitting with wordsegment
│   ├── locations.py           free-text location to country with geonamescache
│   ├── features.py            handcrafted features (counts, abusive words, negations, opinion words)
│   ├── evaluation.py          scores of a model, the metrics file of each notebook
│   ├── tuning.py              hyperparameter tuning with Optuna on the validation split
│   ├── embeddings.py          words of a tweet rewritten in the form GloVe or FastText has, tweet vectors, Doc2Vec training log
│   ├── fine_tuning.py         fine-tuning of a Transformer: model, batches, training, prediction
│   └── plots.py               charts used in the notebooks
├── models/                    saved models (not committed)
└── results/
    ├── figures/               plots from every notebook
    └── metrics/               one metrics file per model notebook
```

## Setup

```bash
git clone https://github.com/abdubakr77/covid-tweets-sentiment-nlp.git
cd covid-tweets-sentiment-nlp
pip install -r requirements.txt
pip install -e .
```

Put `Corona_NLP_train.csv` and `Corona_NLP_test.csv` from Kaggle in `data/raw/`. Notebook 02 downloads the nltk data it needs (stop words, WordNet, part-of-speech tagger), and 03 downloads the opinion lexicon. 05 needs the pretrained GloVe and FastText vectors in `models/` (section 3 of the notebook says which ones).

Run the notebooks in order, 01 to 07: 02 writes the splits that 03 to 06 read. 07 only needs the files in `results/metrics/`, so it runs right after the setup above. 06 needs a GPU: its fixed vectors were run on Kaggle (T4) and its fine-tuning on Colab (L4, 22 GB of memory).

## Author

Abdullah Bakr
