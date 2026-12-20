# human-vs-ai-text-detector

Can a simple model tell human answers from ChatGPT answers, and what happens when
human text is the rare class? This project trains bag-of-words and TF-IDF
logistic-regression detectors on the HC3 corpus, then compares class weights, random
under- and oversampling and SMOTE on a 95/5 split where human text is only 5% of the
data. Everything runs on a laptop CPU in seconds.

```console
$ python -m aidetect "Global warming is a complex issue with many contributing factors. It is important to note ..."

P(ChatGPT-written) = 0.89  ->  AI-like
  pushing towards AI:    important to, overall, it is, important, while
  pushing towards human: many, are also, approach, there, with many
```

> **Limitation up front:** detectors like this are unreliable outside the data they
> were trained on. Do not use this, or any AI-text detector, to decide whether
> someone committed academic misconduct.

## Results

8,000 HC3 questions, each with one human and one ChatGPT answer (16,000 texts). Train
and test are split **by question**, so the two answers to one question never end up on
different sides (12,800 train / 3,200 test). Human is the positive class for every
metric: *human F1*, *macro-F1* over both classes, and *human PR-AUC* (average
precision of the "is human" score).

### 1. Balanced data (50/50)

| model | human F1 | macro-F1 | human PR-AUC |
|:--|--:|--:|--:|
| Binary bag-of-words + LR | **0.981** | **0.981** | **0.998** |
| TF-IDF + LR | 0.970 | 0.970 | 0.996 |

Class weights change nothing here, as expected with 50/50 data
(`results/baselines.md`).

### 2. Imbalanced data (95% AI / 5% human)

Every AI answer is kept and human answers are subsampled to 5%, in both train (6,737
texts) and test (1,684 texts, **84 human**). Resampling is applied to the training
data only, inside the pipeline.

| method | BoW human F1 | BoW macro-F1 | BoW PR-AUC | TF-IDF human F1 | TF-IDF macro-F1 | TF-IDF PR-AUC |
|:--|--:|--:|--:|--:|--:|--:|
| none | 0.746 | 0.868 | **0.928** | 0.000 | 0.487 | 0.856 |
| class weights | 0.854 | 0.923 | 0.924 | **0.797** | **0.894** | 0.894 |
| random undersampling | 0.514 | 0.733 | 0.787 | 0.521 | 0.737 | 0.769 |
| random oversampling | **0.866** | **0.930** | **0.928** | 0.789 | 0.890 | **0.904** |
| SMOTE | 0.764 | 0.877 | 0.872 | 0.764 | 0.877 | 0.888 |

![Precision-recall curves, TF-IDF, 95/5 test set](results/pr_curves_tfidf.png)

**What this shows**

- **Plain TF-IDF + LR collapses to "always AI"** (human F1 0.000, 95% accuracy)
  even though its ranking is decent (PR-AUC 0.856). The problem is the 0.5
  threshold, not the features.
- **Class weights and random oversampling fix most of it** and do about equally
  well. They mainly move the decision threshold, which is why PR-AUC hardly changes.
- **Random undersampling is clearly worst.** Balancing 5% human text by dropping AI
  text throws away about 90% of the training data.
- **SMOTE does not beat simple oversampling.** Interpolating between sparse
  50,000-dimension word vectors makes "texts" that are not like real ones.
- Binary bag-of-words beats TF-IDF throughout. Whether a word appears at all
  (e.g. "it is important to note", "overall") is a strong style signal.
- With only 84 human test texts, differences of a few F1 points are within noise.

## Method

1. **Data** (`aidetect/data.py`): first human and first ChatGPT answer per question.
   HC3's human answers are stored with tokenised spacing ("word , word ."), and the
   ChatGPT answers are not, so a model could cheat on spacing alone. `clean_text`
   undoes this for both before training.
2. **Models** (`aidetect/models.py`): word 1–2-gram features (binary counts or
   sublinear TF-IDF, min_df 3, 50k features) + logistic regression; optional
   class weights or an imbalanced-learn sampler in the same pipeline.
3. **Experiments** (`python -m aidetect.experiments`): baselines on balanced and 95/5
   data, the imbalance comparison, and the PR-curve plot, all saved to `results/`.
4. **CLI** (`python -m aidetect "..."`): the balanced bag-of-words model, with the
   n-grams in the text that push hardest each way.

## Limitations

- **Not for misconduct decisions.** False positives fall hardest on people
  whose writing is formal or formulaic, including many non-native English writers.
- **Dated and narrow:** answers from ChatGPT (early 2023) to ELI5 and Wikipedia
  computer-science questions. Newer models, other prompts, other topics or light
  editing of AI text will break it.
- **Length and register confound.** AI answers are about twice as long (median 1,005
  vs 512 characters) and more formal than Reddit replies, so the model partly
  learns "Reddit vs encyclopaedia" style.
- One random split, small minority test set (84 texts), no confidence intervals.

## How to run

Python 3.10+, CPU only. The first run downloads the two HC3 files (~60 MB) to
`data/cache/`.

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt && pip install -e .
pytest -q
python -m aidetect.experiments          # all tables + PR curve -> results/
python -m aidetect "paste some text here"
```

## Data and licence

[HC3](https://huggingface.co/datasets/Hello-SimpleAI/HC3) (Guo et al., 2023,
arXiv:2301.07597): questions answered by both humans and ChatGPT. The dataset is
CC BY-SA 4.0, except that subsets follow their source's licence where it is stricter.
This project uses only the two English subsets whose licence is clear:

| subset | source | licence used here |
|:--|:--|:--|
| `reddit_eli5` | ELI5 (BSD) | CC BY-SA 4.0 |
| `wiki_csai` | Wikipedia | CC BY-SA 4.0 |

`open_qa` (custom WikiQA licence), `medicine` and `finance` (source licence unknown)
are left out. Data is downloaded at run time and not redistributed here.
