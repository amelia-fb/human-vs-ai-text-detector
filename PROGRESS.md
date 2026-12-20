# Progress

On GitHub as a PUBLIC repo: amelia-fb/human-vs-ai-text-detector (pushed 2026-12-20, made public 2026-12-20).

## Done
- Step 1: licence check (HC3 reddit_eli5 + wiki_csai only, see README) and scaffold
- Step 2: `aidetect.data`: one human + one ChatGPT answer per question, tokenised spacing cleaned (else spacing gives the label away); 8,000 questions (all 842 wiki_csai + 7,158 sampled ELI5) = 16,000 texts; split by question 12,800 / 3,200; 95/5 sets via make_imbalanced: 6,737 train / 1,684 test. Median length: human 512 chars, AI 1,005.
- Step 3: `aidetect.models` + `python -m aidetect.experiments baselines` -> results/baselines.{csv,md}. Balanced: BoW 0.981 F1, TF-IDF 0.970 (PR-AUC ~0.997). 95/5 human F1: BoW 0.746 -> 0.854 weighted; TF-IDF 0.000 (predicts all AI) -> 0.797 weighted.
- Step 4: `python -m aidetect.experiments imbalance` -> results/imbalance.{csv,md}, pr_curves_tfidf.png. 95/5 test (84 human texts) human F1, BoW / TF-IDF: none 0.746 / 0.000, class weights 0.854 / 0.797, undersampling 0.514 / 0.521, oversampling 0.866 / 0.789, SMOTE 0.764 / 0.764. PR-AUC barely moves (0.77-0.93): resampling mostly shifts the threshold; undersampling throws away 90% of AI texts and hurts.
- Step 5: CLI `python -m aidetect "text"` (balanced BoW model, trained on first run, cached in data/cache; shows top n-grams each way, warns under 20 words); full README with results, method, limitations, how to run

## Next
- All 5 planned steps done. Ideas: bootstrap CIs, threshold tuning vs resampling, a small transformer for comparison, test on newer model outputs.

## How to resume
```bash
cd ~/Documents/portfolio/human-vs-ai-text-detector
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt && pip install -e .
pytest -q
```
