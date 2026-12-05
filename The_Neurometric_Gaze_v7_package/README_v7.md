# The Neurometric Gaze — Beyond the Unheard (v7.0)

**Creator:** Agil Chiragli  
**Status:** Evidence-integrated research prototype — not a validated instrument  
**License:** CC-BY-NC-4.0 (project code; third-party datasets retain their own licences/terms)

## What changed in v7.0

- Replaced the v6 story-analysis function with a more conservative exploratory engine.
- Added role-level speaker cues (presenter, journalist, psychologist, viewer, reader, interviewee, researcher, editorial voice).
- Added cross-sentence belief-change detection for common English patterns.
- Added a `possible_sarcasm` review flag instead of treating sarcasm as straightforward endorsement.
- Separates reported stigma, rejected stigma, past self-stigma, belief reversal and reduced-shame/recovery language.
- Removed duplicate top-level function definitions from the merged application.
- Added **17 · Open Data & Evidence**, with verified public survey/corpus sources, a CSV/XLSX structural audit and a binary labelled-corpus evaluation panel.
- The labelled-corpus panel reports N, accuracy, precision, recall, F1 and a confusion matrix. It does not train or tune the model.
- Existing synthetic intervention simulations remain explicitly synthetic and must not be reported as observed findings.

## Important scientific limits

1. The v7 text engine is still a **rule-based heuristic**, not a validated NLP model. It is not a clinical tool and does not diagnose, screen or estimate individual risk.
2. Speaker labels are role-level heuristics, not verified identities. Multi-speaker sentences, nested quotations, sarcasm, idiom and Azerbaijani morphology remain difficult.
3. `stigma_present` means stigma-related wording was detected. It does **not** mean the speaker endorses stigma. The evaluation panel is a first-pass binary baseline and does not reproduce a 28-category taxonomy.
4. The app catalogues real datasets and allows user-supplied public files to be inspected/evaluated. It does not silently download, redistribute or claim to have embedded the third-party microdata. The user must download files from the original provider and comply with each dataset's licence and access conditions.
5. A cross-sectional survey cannot establish that media exposure caused an attitude or help-seeking outcome. Content analysis and audience-effects research are separate evidence layers.
6. Do not tune the engine on a held-out test set. Use a frozen independent test set once, report class balance and uncertainty intervals, and retain a separate external validation corpus.
7. Cross-country comparisons require checking translations, sampling weights and measurement invariance. A scale validated in one country cannot automatically be assumed equivalent in another.

## Real data and evidence sources catalogued in the app

### 1. Wellcome Global Monitor 2020 — Mental Health
- Wellcome provides the report, questionnaire, methodology, CSV dataset, SPSS file and country/demographic crosstabs.
- A published analysis reports 117,088 respondents across 111 countries. Check the dataset's exact sampling, weighting and variable documentation before analysis.
- Suitable for descriptive/cross-national analysis of mental-health experiences, public views and perceived helpfulness; it is not a direct news-content corpus.
- Source: https://wellcome.org/insights/reports/wellcome-global-monitor-mental-health/2020

### 2. Mental Health Stigma Benchmark (Baes et al., 2026)
- Human-annotated benchmark of 470 news/social-media excerpts, six mental-health conditions and a 28-category taxonomy; annotator-level data are also provided.
- The gold config includes news excerpt text; Reddit text is restricted to approved researchers. Benchmark sampling is enriched for evaluation and is not a representative estimate of stigma prevalence.
- Source/data: https://huggingface.co/datasets/jemimakang/mh_stigma
- Project/paper: https://naomibaes.github.io/project/stigma_benchmark/
- Paper: https://scispace.com/papers/automatic-evaluation-of-mental-health-stigma-in-online-3wttx1jfb122

### 3. Depression stigma linguistic dataset (Li et al., 2018)
- Two XLSX files with linguistic features and stigma labels/types; CC BY 4.0 according to the dataset record.
- Source: https://data.mendeley.com/datasets/v3rsyd5c68/1

### 4. Eurobarometer 64.4 / Special Eurobarometer 248
- Historical cross-national mental-wellbeing survey collected in 2005–2006. The microdata and documentation are catalogued by GESIS/ICPSR; registration may be required.
- It is not a contemporary media-effects survey and should not be treated as a direct stigma scale without reviewing the questionnaire.
- Source: https://search.gesis.org/research_data/ZA4416

### 5. Mental-Health Stigma Interview Corpus (Meng et al., ACL 2025)
- Expert-annotated corpus of 4,141 snippets from 684 participants. Its human-chatbot interview context differs from news articles and organic social media.
- Source: https://github.com/HanMeng2004/Mental-Health-Stigma-Interview-Corpus
- Paper: https://aclanthology.org/2025.acl-long.272/

## Research findings that shaped v7

- Baes et al. (2026) report that stigma is not interchangeable with negative sentiment, toxicity or hate speech; generic proxies perform poorly and LLMs can overpredict stigma without explicit operational rules.
- Jilka et al. (2022) demonstrate a service-user-supervised pipeline using 13,313 public schizophrenia-related tweets and manual labels from two service-user researchers on 746 tweets.
- Zhou et al. (2019) show that cross-cultural measurement invariance must be tested; the examined scales did not all show full invariance across Chinese and German student samples.
- Ross et al. (2019) found the media-effects evidence base limited and called for higher-quality studies.

## Install and run

```bash
python -m venv .venv
source .venv/bin/activate  # Windows: .venv\\Scripts\\activate
pip install -r requirements_v7.txt
streamlit run The_Neurometric_Gaze_v7.py
```

## Evaluate on an external labelled CSV

1. Download a dataset from its original source and read its licence and data documentation.
2. For the Baes et al. benchmark, use the **gold** configuration where available. Do not use annotator rows as independent text examples and do not leak training items into the test set.
3. Open **17 · Open Data & Evidence** and upload the labelled CSV.
4. Select the text column and the binary gold label column. Accepted binary labels include `yes/no`, `true/false`, `1/0`, `stigma/non-stigma`.
5. Run the evaluation once on the frozen test set. Record dataset version, split, date, N, class balance, accuracy, precision, recall, F1 and the confusion matrix. Add confidence intervals and inter-annotator reliability in the research report.
6. Interpret the score only as the performance of this simple binary wording detector on that specific dataset. It is not clinical validity, causal evidence, or proof of cross-language generalization.

## Verification performed for this build

- Python syntax compilation: passed (`py_compile`).
- Focused analyzer smoke checks: passed for the supplied difficult test passage on (a) a quoted past belief, (b) a subsequent belief reversal, (c) a sarcastic viewer response, (d) a rejected stereotype in a psychologist's explanation, and (e) reduced shame in a recovery context.
- Duplicate top-level function definitions: removed in the v7 file.
- Full Streamlit UI/integration test: **not run in this build environment** because Streamlit was not installed here. Install requirements and test the live UI before deployment.
- No independent gold-standard performance score is claimed in this README.
