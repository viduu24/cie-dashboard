# Canine CIE multi-omics dashboard

Interactive Streamlit dashboard for a longitudinal study of dogs with chronic inflammatory enteropathy (CIE),
combining **16S microbiome**, **faecal lipidomics** and **polar metabolomics**, followed from active disease to
remission under diet (FRE), faecal transplant (FMT) and immunosuppressant (IRE) treatment.

> **Unpublished data.** Keep this repository and the deployed app **private**.

## What's in the dashboard

| Tab | Purpose |
|---|---|
| Read me | In-app guide: data, processing, how to read each page, glossary, caveats |
| Overview | Study at a glance; single-dog profiles |
| Microbiome | Composition, diversity, ordination, key taxa, Active vs Remission, FMT engraftment |
| Metabolome | PCA, Active vs Remission, compound explorer, bile acids & SCFAs, lipid classes |
| Integration | Bacteria × metabolite correlations; all visits / first + last / baseline / last; within-dog views |
| Treatment groups | First → last change compared across FRE / FMT / IRE |
| Data & QC | Read depth, controls, ASV-ID check, internal standards, missingness, sample map |

## Repository layout

```
app.py                  Streamlit dashboard
clean.py                Step 1: cleans + validates raw files -> data/clean/
requirements.txt        Python packages
.streamlit/config.toml  Streamlit settings
data/clean/             Cleaned tables the app reads (output of clean.py)
data/raw/               Raw lab files (NOT committed; see .gitignore)
DEPLOY.md               Step-by-step deployment to Streamlit Community Cloud
```

## Run locally

```bash
pip install -r requirements.txt
python clean.py          # only when raw data change; writes data/clean/ + validation_report.md
streamlit run app.py     # opens http://localhost:8501
```

`clean.py` expects the raw files in `data/raw/`; file and sheet names are set in `CONFIG` at the top of the script.
Read `data/clean/validation_report.md` after each run.

## Deploy

See **DEPLOY.md**: private GitHub repo → private Streamlit Community Cloud app → invite viewers by email.
An optional password screen is enabled by adding `password = "..."` under the app's **Secrets**.

## Processing choices (summary)

- Datasets linked on **Dog number + Visit**; only faecal 16S samples are linked to metabolomics.
- Microbiome: genus-level aggregation, relative abundance for composition, rarefaction for diversity,
  CLR for statistics and correlations.
- Metabolomics: dry-weight normalisation (default), log2, features missing in >50% of samples dropped,
  half-minimum imputation.
- Statistics are exploratory: paired / within-dog options account for repeated sampling; FDR (Benjamini–Hochberg)
  correction for multiple testing.

## Known data issues

Listed in the validation report and the in-app *Read me → Open questions*: ASV IDs not consistent between
samples (genus level used instead), wet vs dry weight, duplicate `PC 36:4`, compounds in multiple panels,
`STD…*` polar columns, one visit with mismatched dates.
