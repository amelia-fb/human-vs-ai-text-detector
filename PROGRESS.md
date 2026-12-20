# Progress

Local only: no GitHub repo yet (waiting for Maya's own yes).

## Done
- Step 1: licence check (HC3 reddit_eli5 + wiki_csai only, see README) and scaffold

## Next
- Step 2: data prep: balanced set + 95/5 human-minority set, split by question; tests
- Step 3: baselines: binary BoW and TF-IDF + logistic regression (plain vs class-weighted)
- Step 4: imbalance: random under/oversampling, SMOTE; minority F1, macro-F1, PR-AUC; PR curve
- Step 5: CLI `python -m aidetect "text"` + README (results, method, limitations)

## How to resume
```bash
cd ~/Documents/portfolio/human-vs-ai-text-detector
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt && pip install -e .
pytest -q
```
