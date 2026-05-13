# Who Speaks for Whom? LLM-Generated Survey Data as a Proxy for Public Opinion

**ACL 2026 | NLP+CSS Workshop**

> **Authors:** Radhakrishnan et al. *(fill in co-authors)*

---

## Overview

This repository contains the analysis code and model output data for the paper **"Who Speaks for Whom? LLM-Generated Survey Data as a Proxy for Public Opinion"**. The study evaluates whether large language models (LLMs) can serve as synthetic survey respondents — simulating public opinion across demographic groups — and rigorously quantifies how well (or poorly) their responses mirror real human survey data.

Five open-weight LLMs are conditioned on individual-level demographic profiles and asked to answer questions from an American Values survey (measuring attitudes on **Equality**, **Liberty**, and **Progress**). The analysis compares model responses against a real human survey sample across multiple dimensions: distributional fidelity, response consistency, directional bias, and uncertainty hedging in reasoning text.

---

## Models Evaluated

| Model | Parameters |
|---|---|
| Meta Llama 3.1 Instruct | 8B |
| Meta Llama 3.3 Instruct | 70B |
| OLMo 3 Instruct | 7B |
| OLMo 3 (1025) | 7B |
| OLMo 3.1 Instruct | 32B |

All models were run at **temperature = 0.1** with two prompt strategies:
- `reasoning_first` — model generates a rationale before stating its final answer
- `final_choice_first` — model states its answer before providing reasoning

Each (respondent, question, prompt type) combination is answered across **multiple independent runs** to measure response consistency.

---

## Repository Structure

```
.
├── metrics/                    # Analysis code (Python package)
│   ├── data.py                 # Data loading, parsing, and preprocessing
│   ├── demographics.py         # Target-level aggregation and demographic drilldown
│   ├── emd.py                  # Earth Mover Distance (Wasserstein-1) computation
│   ├── hedge.py                # Hedging language detection via spaCy NLP
│   ├── icc.py                  # Intraclass Correlation Coefficient (ICC 1,1 and 1,k)
│   ├── plotting.py             # Visualization (scatter plots, hexbins)
│   ├── regression.py           # OLS regression with demographic predictors
│   ├── report.py               # Summary report generation
│   ├── settings.py             # Constants (question prefixes, demographic columns)
│   ├── utils.py                # Utility functions (file discovery)
│   └── variance.py             # Score variance and variance partitioning
│
└── Output/                     # Model completions (input data for analysis)
    └── temp_0.1/               # Outputs at temperature 0.1
        ├── Llama-3.1-8B-Instruct/
        ├── Llama-3.3-70B-Instruct/
        ├── Olmo-3-1025-7B/
        ├── Olmo-3-7B-Instruct/
        └── Olmo-3.1-32B-Instruct/
```

---

## Metrics

### Response Consistency
- **Score Variance** — Overall and within-target (per respondent × question) variance across runs; measures how stable a model's answers are when re-prompted identically.
- **ICC(1,1) / ICC(1,k)** — One-way random-effects intraclass correlation across runs; provides a reliability coefficient with 90% and 95% confidence intervals and F-test significance.

### Distributional Fidelity
- **Earth Mover Distance (EMD / Wasserstein-1)** — Discrete transport distance between the distribution of model scores and human scores on the 0–10 integer scale. Computed overall, per run, and per question.

### Directional Bias & Accuracy
- **OLS Regression — Bias** (`target = LLM mean score`) — estimates whether demographic subgroups systematically shift model responses up or down relative to the human baseline.
- **OLS Regression — Signed Error** (`target = mean_score − human_score`) — estimates directional prediction error by demographic group.
- **OLS Regression — Absolute Error** (`target = |mean_score − human_score|`) — estimates overall prediction inaccuracy by demographic group.
- **OLS Regression — EMD** (`target = per-target EMD`) — estimates distributional distortion by demographic group.

### Linguistic Uncertainty
- **Hedging Analysis** — spaCy-based detection of hedging/uncertainty language in model reasoning text (e.g., *"I think"*, *"perhaps"*, *"it depends"*). Reports percentage of responses containing hedge terms and hedge token rate. Phrase matches take precedence to avoid double-counting.

### Demographic Decomposition
- **Variance Partitioning** — Partial η² (Type II SS) for each demographic predictor; quantifies how much of the response variance is attributable to region, gender, age, race, education, party ID, and employment status.
- **OLS Regression — Human Score** (`target = human_score`) — baseline model of how demographics predict real human survey responses; used for comparison against LLM behaviour.

All regressions use explicit reference categories (Democrat, Female, Caucasian/White, Bachelor's degree, Employed full-time, 18–29, Midwest) and include question fixed effects as controls. Analyses are run both overall and separately for each dimension (Equality, Liberty, Progress).

---

## Data Format

Each model's output is stored as a JSONL file under `Output/temp_0.1/{model_name}/completions_{timestamp}.jsonl`. Each line is a JSON object representing one survey respondent:

```json
{
  "row_idx": 0,
  "json_input": "{'state': 'Rhode Island', 'gender': 'Female', ...}",
  "columns": {
    "Equality_1_q": {
      "value_question_text": "All people are equal, regardless of...",
      "reasoning_first": {
        "runs": [
          {
            "text": "...",
            "parsed": {
              "reasoning": "I believe...",
              "final_choice": 10
            },
            "error": null
          }
        ]
      },
      "final_choice_first": { "runs": [...] }
    }
  }
}
```

Scores are integers on a **0–10 scale**. Questions are prefixed by dimension: `Equality_`, `Liberty_`, or `Progress_`.

The human survey CSV (ground truth) is expected separately and must include demographic columns: `state`, `age`, `gender`, `hisp`, `race`, `educ`, `regvote`, `partyid`, `employme`, plus question columns matching the same prefixes.

> **Note:** The `Output/` directory is not tracked in this repository due to file size constraints (individual JSONL files are 1–3 GB). Data will be made available via a public data repository prior to publication.

---

## Installation

**Python 3.10+** is required.

```bash
# Clone the repository
git clone https://github.com/rvenka31/nlpcss_llm_proxy_in_public_opinion_survey.git
cd nlpcss_llm_proxy_in_public_opinion_survey

# Install dependencies
pip install -r requirements.txt

# Download the spaCy language model (required for hedging analysis)
python -m spacy download en_core_web_sm
```

---

## Usage

The `metrics` package is designed to be imported and called from a driver script. A minimal example:

```python
from pathlib import Path
from metrics.data import load_human_long, iter_prompt_records
from metrics.hedge import HedgeMatcher
from metrics.icc import summarize_icc
from metrics.emd import summarize_emd
from metrics.variance import summarize_variance
from metrics.demographics import analyze_target_level, analyze_demographics
from metrics.regression import ols_regression_analysis
from metrics.settings import DEMO_COLS

# Paths
human_csv = Path("path/to/human_survey.csv")
hedge_csv = Path("path/to/hedge_terms.csv")
jsonl_path = Path("Output/temp_0.1/Llama-3.1-8B-Instruct/completions_20260213_162619.jsonl")

# Load human data
human_long, human_demo, human_question_wide = load_human_long(human_csv)

# Load model completions
hedge_matcher = HedgeMatcher.from_csv(hedge_csv)
run_df = iter_prompt_records(jsonl_path, prompt_type="reasoning_first", hedge_matcher=hedge_matcher)

# Run analyses
variance_overall, variance_by_q, within_target = summarize_variance(run_df)
icc_df = summarize_icc(run_df)
emd_overall, emd_by_run, emd_by_question = summarize_emd(run_df, human_long)
target_df = analyze_target_level(run_df, human_demo, human_long)
```

---

## Citation

If you use this code or data, please cite:

```bibtex
@inproceedings{radhakrishnan2026whospeaks,
  title     = {Who Speaks for Whom? {LLM}-Generated Survey Data as a Proxy for Public Opinion},
  author    = {Radhakrishnan et al.},
  booktitle = {Proceedings of the ACL 2026 Workshop on NLP+CSS},
  year      = {2026}
}
```

---

## License

*(Add license here)*
