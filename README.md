# human-vs-ai-text-detector

Classifying answers as written by a human or by ChatGPT, and comparing ways to cope
when human-written text is the rare class (95/5 imbalance).

Work in progress: see [PROGRESS.md](PROGRESS.md).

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
