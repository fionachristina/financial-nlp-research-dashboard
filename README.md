# Financial NLP research dashboard

Interactive portfolio and reproducible evaluation dashboard for Fiona Ochieng's MSc Data Science research. The study compared original Qwen2.5-1.5B-Instruct with task-specific 4-bit QLoRA adapters on two held-out financial NLP benchmarks.

## Key findings

- Financial PhraseBank (unanimous-label subset): 339 matched held-out statements, macro-F1 69.80% → 97.99% (+28.19 percentage points, paired 95% confidence interval +23.76 to +32.86 pp).
- Neutral statements incorrectly classified positive: 118/208 → 1/208. Positive precision 40.98% → 98.80%.
- FinQA: 1,147 matched held-out questions, execution accuracy 1.31% → 66.87%; much of the gain coincided with improved output format adherence.
- Development-only sensitivity study: nine configurations, on 512 training and 100 development examples. These results did not change the final test protocol.

## View locally

Open `index.html` in a browser. The static HTML/CSS/JavaScript needs no backend, GPU, API key, or external dependencies. It includes a portfolio summary with a plain-language introduction and conclusion, a guide to terminology and illustrative examples, experiment details, filters, confusion matrices, compute comparisons, and aggregate CSV downloads for further analysis. The illustrative examples are fictional and are not recorded model outputs or evaluated data. This presentation-only revision leaves the saved experiment metrics and data unchanged.

## Reproduce the aggregate inputs

The source of truth is the archived Kaggle notebook outputs. Run:

```bash
python3 build_data.py /path/to/Fiona_Ochieng_Financial_NLP_Kaggle_Code_and_Results.zip
```

The Python script validates paired records, counts, metrics, and confusion matrices before generating the aggregate data and CSVs. The archive itself, raw data, individual prediction text, test IDs, model weights, optimizer state, and thesis draft are **not included**. Original notebook links may require repository-owner permission. No live market prediction, ticker matching, or production social-media validation is claimed. Paired bootstrap intervals quantify uncertainty conditional on this frozen model pair and test sample, not variation across training seeds.

### Source benchmarks

- [FinQA](https://aclanthology.org/2021.emnlp-main.300/)
- [Financial PhraseBank](https://arxiv.org/abs/1307.5336)
- [Qwen2.5 Technical Report](https://arxiv.org/abs/2412.15115)

Only aggregate results and the dashboard implementation are published in this repository.
