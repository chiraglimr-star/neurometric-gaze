# The Neurometric Gaze — Beyond the Unheard (v6.0)

A Streamlit research prototype for exploratory mental-health media-text analysis and research workflows.

## Run locally

```bash
python -m venv .venv
source .venv/bin/activate  # Windows: .venv\\Scripts\\activate
pip install -r requirements.txt
streamlit run app.py
```

## v6.0 text-engine changes

- Separates **stigma wording** from **apparent stance**.
- Adds heuristic speaker/source attribution: reported/quoted source, first-person narrator, or narrative/editorial voice.
- Detects direct quotation marks and common reporting verbs.
- Tracks explicit belief reversal (e.g., “I used to believe … but I no longer think that way”).
- Separates past belief from current self-directed language; a first-person stigma phrase is not automatically classified as current internalized stigma.
- Counts document-level anti-stigma and endorsement cues conservatively; third-party opinions are not automatically treated as author endorsement.
- Adds a sentence-level audit table with source, stance, temporal status and reasoning.
- Preserves explainability and the existing research, survey, psychometric and validation sections.

## Important scientific limitations

This remains a **rule-based heuristic**, not a validated NLP model, diagnostic instrument, or measure of audience effects. It can still fail on sarcasm, long-distance attribution, ambiguous pronouns, nested quotations, complex syntax, code-switching, Azerbaijani morphology and context beyond sentence boundaries. Its lexical tone score is not a validated emotion measure.

No real-world accuracy is claimed. The included smoke tests are developer-authored software checks, not independent human annotation, representative data, or scientific validation. Do not report their pass rate as model accuracy. A credible validation study requires a sampled real corpus, a preregistered codebook, at least two independent trained annotators, adjudication, inter-rater reliability (e.g., Krippendorff's alpha or Cohen's kappa as appropriate), leakage-aware splits, external evaluation, per-class metrics and confidence intervals.

Text classification does not establish that media caused changes in stigma or help-seeking. Audience effects require a separate appropriately designed experiment or longitudinal study.

The crisis phrase screen is not a clinical risk assessment. A positive or negative text flag must not be used to diagnose or determine an individual's risk.

## Smoke tests

```bash
python test_v6_smoke.py
```

These checks test a few known edge cases and are not an independent evaluation dataset.
