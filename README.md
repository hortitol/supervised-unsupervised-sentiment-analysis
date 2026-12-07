# Movie Review Sentiment Analysis

A Python implementation of a **sentiment analysis system** for binary opinion classification in movie reviews. The project compares supervised machine learning algorithms with an unsupervised lexical approach based on WordNet, SentiWordNet, and semantic disambiguation using Lesk.

## Overview

This project explores two complementary approaches to automatically detecting positive and negative opinions in text. It was developed as part of a Human Language Processing (PLH) of UPC practical assignment.

The implementation uses the **NLTK Movie Reviews Corpus**, which contains 2,000 movie reviews: 1,000 positive and 1,000 negative. The unsupervised approach additionally relies on SentiWordNet, a lexical resource that assigns positive, negative, and objective sentiment scores to WordNet synsets.

The project is divided into two main parts:

- **Part 1 - Supervised Sentiment Analysis:** Implementation and comparison of three machine learning classifiers using scikit-learn:
  - Support Vector Machine (SVM).
  - Random Forest.
  - Perceptron.

  The reviews are transformed into numerical Bag-of-Words representations using `CountVectorizer`. Seven different text preprocessing configurations are evaluated, combining lemmatization, stop word removal, and Part-of-Speech (POS) filtering. Hyperparameters are optimized using GridSearchCV and 5-fold stratified cross-validation.

  The best-performing configuration uses a Random Forest classifier with a vocabulary minimum document frequency of 6, achieving a test accuracy of **84.75%**.

- **Part 2 - Unsupervised Sentiment Analysis:** Implementation of a custom lexical sentiment classifier (`Senti_NoSupervisat`) based on WordNet and SentiWordNet. The model identifies the possible meanings of words (synsets), optionally applies Lesk for context-based word sense disambiguation, and retrieves their corresponding sentiment scores.

  Different configurations are explored, including seven preprocessing types, sentence-level or document-level context, grammatical categories, and three sentiment aggregation metrics: mean, logarithmic ratio, and count. A manual grid search evaluates 378 parameter combinations to identify the best configuration.

  The final configuration uses lemmatization, Lesk disambiguation with sentence-level context, adjectives only, and mean-based sentiment aggregation.

The experiments show that the supervised Random Forest model achieves better classification performance than the unsupervised lexical approach. However, the latter provides an alternative when labelled training data is unavailable.

> **Language Note:** Although this README and the repository structure are in English, the source code, comments, variable names, notebook explanations, and technical report (`report.pdf`) are written primarily in **Catalan**, with some Spanish expressions. The movie reviews used for experimentation are in **English**.

## Authors

- [**Uriel Gil Palma**](https://github.com/urielopp)
- **Hugo Ortí Toledo**

## Repository Structure

```text
movie-review-sentiment-analysis/
├── sentiment_analysis.ipynb  # Complete implementation and experiments
├── report.pdf                # Full technical report (in Catalan)
└── README.md                 # Project documentation
```

## Requirements & Data

### Software & Libraries

- **Python 3.x**
- [**NLTK**](https://www.nltk.org/) (used for natural language processing, tokenization, POS tagging, WordNet, SentiWordNet, and the Movie Reviews Corpus).
- [**scikit-learn**](https://scikit-learn.org/) (used for supervised classifiers, text vectorization, cross-validation, hyperparameter optimization, and evaluation metrics).
- [**contractions**](https://pypi.org/project/contractions/) (used for expanding English contractions during text preprocessing).
- [**Matplotlib**](https://matplotlib.org/) (used for plotting and confusion matrix visualization).

The project also uses Python standard libraries:
- `re` (regular expressions for text preprocessing).
- `math` (mathematical operations).
- `collections` (frequency counting and document analysis).

Install the required external dependencies via `pip`:

```bash
pip install nltk contractions scikit-learn matplotlib
```

The implementation is contained in a Jupyter Notebook, so a Jupyter environment is also required to execute it.

### NLTK Resources

The notebook automatically downloads the following NLTK resources:

- `movie_reviews`
- `stopwords`
- `wordnet`
- `omw-1.4`
- `averaged_perceptron_tagger_eng`
- `punkt_tab`

Additionally, the unsupervised model requires the **SentiWordNet** corpus, which must be downloaded separately if it is not already available:

```python
import nltk
nltk.download('sentiwordnet')
```

### Data

The project uses the **NLTK Movie Reviews Corpus**, containing 2,000 English movie reviews:

- **Positive reviews:** 1,000.
- **Negative reviews:** 1,000.

The dataset is automatically downloaded through NLTK and does not need to be included in this repository.

The corpus is divided into:
- 80% for training (1,600 reviews).
- 20% for testing (400 reviews).

The unsupervised model also uses **SentiWordNet**, a lexical resource built on top of WordNet that provides positive, negative, and objective sentiment scores for different word senses (synsets).

No external datasets or additional data files need to be manually provided.

## Usage

Open `sentiment_analysis.ipynb` using Jupyter Notebook or JupyterLab.

The notebook contains the complete implementation and execution of both approaches, including:

1. Loading the NLTK resources and preparing the Movie Reviews Corpus.
2. Text preprocessing using seven different configurations.
3. Evaluation of preprocessing strategies and vocabulary size.
4. Training and hyperparameter optimization of SVM, Random Forest, and Perceptron classifiers.
5. Implementation of the unsupervised SentiWordNet-based sentiment classifier.
6. Exploration of 378 parameter combinations for the unsupervised model.
7. Evaluation of both approaches, including confusion matrices and error analysis.
8. Comparison of the final supervised and unsupervised models.

Execute the notebook cells sequentially to reproduce the experiments and results.

**Note:** NLTK resources are downloaded automatically during execution, except for `sentiwordnet`, which may need to be downloaded separately as explained above.
