# Submission Checklist — Nexus Customer Review Insights Engine

This checklist outlines the contents, execution instructions, data regeneration steps, and quality control auditing for the project submission.

---

## 1. Submission Package Contents

The repository and submission archive contain the following core components:

- **`README.md`**: Complete system architecture, evaluation results, domain warnings, Drop-your-data feature guide, screenshots, and run documentation.
- **`SUBMISSION_CHECKLIST.md`**: Submission verification, execution instructions, and component auditing (this document).
- **`requirements.txt`**: Pinned Python dependencies for reproducible execution with Python 3.11.
- **`Dockerfile` & `Dockerfile.dashboard`**: Container specifications for FastAPI backend and Streamlit dashboard.
- **`docker-compose.yml`**: Multi-container orchestration definition for API and Dashboard services.
- **`.dockerignore` & `.gitignore`**: Git and Docker ignore configurations excluding datasets, models, temporary files, and environments.
- **`src/`**: Core application logic:
  - `src/api/main.py`: FastAPI backend implementing `/sentiment`, `/themes`, `/summary/{id}`, and `/search`.
  - `src/api/dropbox_router.py`: FastAPI endpoints for `GET /dropbox/limits` and `POST /dropbox/analyze`.
  - `src/api/explore_router.py`: FastAPI endpoints for `GET /review/{id}`, `GET /similar/{id}`, and `GET /methodology`.
  - `src/dropbox/`: Complete Drop-your-data pipeline (loader, cleaning, regex PII redaction, TF-IDF sentiment scoring, centroid-based theme matcher, error models, and pipeline runner).
  - `src/cleaning.py`, `src/complaints.py`, `src/complaint_types.py`, `src/db.py`, `src/llm.py`, `src/sentiment.py`, `src/summaries.py`, `src/topics.py`: Data ingestion, database population, and modeling utilities.
- **`app/`**:
  - `app/dashboard.py`: Interactive Streamlit dashboard with 6 tabs: Overview, Theme Explorer, Search, Drop your data, Methodology, and Complaints (exploratory).
- **`.streamlit/`**:
  - `.streamlit/config.toml`: Light and dark theme configurations.
- **`tests/`**: Pytest test suite (52 passing tests):
  - `tests/test_api.py`: 7 integration tests for core REST endpoints.
  - `tests/test_explore_api.py`: 7 integration tests for explore REST endpoints.
  - `tests/test_dashboard.py`: 2 Streamlit `AppTest` test cases.
  - `tests/test_dashboard_v12.py`: 2 Streamlit `AppTest` test cases for v1.2 tabs and components.
  - `tests/test_dropbox_api.py`: 22 integration tests (15 base + 7 formula injection) for `/dropbox` endpoints.
  - `tests/dropbox/test_dropbox.py`: 12 unit tests for the dropbox package.
- **`scripts/`**:
  - `scripts/acceptance_dropbox.py`: Automated end-to-end acceptance test script covering cold-start, held-out accuracy, non-Amazon text, error handling, PII/formula guard, AppTest, and snapshot parity.
  - `scripts/evaluation_upgrade.py`: Standalone evaluation upgrade script computing bootstrap CIs, McNemar tests, ECE/calibration, and slice analysis.
- **`results/`**: Analytical outputs, documentation, and visual evidence:
  - `results/dropbox_notes.md`: Profiling timings, architectural constraints, acceptance check outputs, and snapshot lines.
  - `results/evaluation_upgrade.md`: Comprehensive documentation of the evaluation upgrade.
  - `results/evaluation_upgrade.csv`: Bootstrap 95% confidence intervals and paired differences.
  - `results/mcnemar_tests.csv`: McNemar exact binomial tests on discordant pairs.
  - `results/calibration.csv` & `calibration_summary.csv`: Reliability binning and Expected Calibration Error summary.
  - `results/calibration.png`: Calibration reliability diagram.
  - `results/slice_analysis.csv`: Length quartiles, confidence bands, and theme slice analysis.
  - `results/notes.md`: Detailed methodological documentation.
  - `results/verification_report.md`: Grounded summary citation audit and quality assessment.
  - `results/sentiment_comparison.csv` & `sentiment_comparison.png`: Baseline and fine-tuned sentiment evaluations.
  - `results/topic_comparison.csv`: LDA and BERTopic coherence metrics.
  - `results/complaint_by_theme.csv`, `complaint_by_theme_v2.csv`, `complaint_type_counts.csv`, `complaint_type_counts_v2.csv`, `complaint_topic_summary.csv`: Complaint taxonomy outputs.
  - `results/screenshots/`: Full-page dashboard captures (`01_overview.png`, `02_theme_explorer.png`, `03_mixed_theme_warning.png`, `04_search_results.png`, `05_drop_your_data_empty.png`, `06_drop_your_data_results.png`, `07_overview_light.png`, `07_overview_dark.png`, `08_methodology.png`, `09_complaints.png`).
- **`config/`**:
  - `config/complaint_types.json` and `config/complaint_types_v2.json`: Taxonomy definitions and prototype sentences.
- **`notebooks/`**: Research and development notebooks (`01_explore.ipynb` through `10_complaint_types.ipynb`).

---

## 2. How to Run

### (a) Python Virtual Environment Setup

The system requires **Python 3.11**:

```bash
# Clone and enter the repository
git clone https://github.com/Hecker-12/Nexus---Review_Insights.git
cd Nexus---Review_Insights

# Create virtual environment
python -m venv .venv311

# Activate virtual environment
# Windows:
.venv311\Scripts\activate
# Linux/macOS:
source .venv311/bin/activate

# Install all pinned dependencies
pip install -r requirements.txt
```

### (b) Running the FastAPI Backend and Streamlit Dashboard

```bash
# Terminal 1: Launch FastAPI REST backend (port 8000)
uvicorn src.api.main:app --host 127.0.0.1 --port 8000 --reload

# Terminal 2: Launch Streamlit Dashboard (port 8501)
streamlit run app/dashboard.py
```

- Dashboard UI: `http://localhost:8501`
- Interactive API Documentation: `http://localhost:8000/docs`

### (c) Running Tests

```bash
# Run the full 52-test suite
pytest tests/ -v

# Run the automated acceptance test script
python scripts/acceptance_dropbox.py
```

### (d) Running with Docker Compose

```bash
docker compose up
```

> **Note on Docker Images**: Docker images predate the Drop-your-data feature and were not rebuilt.

---

## 3. Data & Model Exclusions and Regeneration Order

The `data/` and `models/` directories are intentionally excluded from version control to prevent committing large binary artifacts (`ft_preds.parquet` and `theme_summaries.json` are not in the repository).

To regenerate all processed data and model artifacts from scratch:

1. **`notebooks/01_explore.ipynb` (or `python src/cleaning.py`)**: Cleans and normalizes raw reviews, creating `data/processed/reviews_clean.parquet`.
2. **`notebooks/02_sentiment_baseline.ipynb`, `03_vader.ipynb`, `04_transformer.ipynb`**: Evaluates baseline models (TF-IDF, VADER, DistilBERT zero-shot).
3. **`notebooks/05_compare.ipynb`**: Merges precomputed fine-tuned predictions (`ft_preds.parquet`) into `data/processed/test_preds.parquet` and runs the model comparison.
4. **`scripts/evaluation_upgrade.py`**: Computes 95% bootstrap confidence intervals, McNemar exact tests, calibration curves (ECE), and slice analysis tables.
5. **`notebooks/06_embeddings.ipynb`**: Computes 384-dimensional unit-normalized embeddings via `all-MiniLM-L6-v2`, saving `data/processed/embeddings.npy`.
6. **`notebooks/07_lda.ipynb` and `08_bertopic.ipynb`**: Trains LDA and initial BERTopic v1/v2 models.
7. **`notebooks/08_bertopic.ipynb`**: Hierarchically merges micro-clusters into 29 themes, creating `data/processed/topics_v1_merged.parquet`.
8. **`notebooks/09_complaints.ipynb` & `10_complaint_types.ipynb` (exploratory)**: Fit BERTopic on negative reviews and run prototype-based complaint taxonomy matching.
9. **Grounded Summaries**: `src/summaries.py` is a library without a command-line entry point; the summaries were generated by code run outside this repository, require `GEMINI_API_KEY` and `LLM_MODEL`, and will vary between runs.
10. **`src/db.py`**: Builds SQLite database `data/processed/insights.db` with relational tables (`reviews`, `themes`, `summaries`) via `python src/db.py`.

---

## 4. Quality Control Audit: Who Checked What

| Component / Task | Automatic Checks | LLM Reviewer | Human (me) |
|:---|:---|:---|:---|
| **Sentiment Model Evaluation** | Accuracy, macro F1, confusion matrices on the held-out 10,000-review test split | Error sample inspections | Not done |
| **Evaluation Upgrade** | 2,000 bootstrap resamples (95% CIs), McNemar exact discordant tests, ECE calculation, slice analysis | None | Not done |
| **Grounded Summaries** | Citation parsing, word overlap validation (2 false alarms noted), 6 not checked | 18 claims reviewed (14 supported, 4 partly supported, 0 unsupported) | Not done |
| **Theme Labels** | None | Gemini drafted initial labels; Claude suggested 22 adjustments, I approved them | Approval only |
| **Topic Quality** | None | Spot-check of 5 thematic clusters | Not done |
| **Complaint Taxonomy** | Cosine similarity ($\ge 0.30$) and margin ($\ge 0.03$) threshold enforcement | Inspection of ~10 sample reviews per complaint type | Not done |
| **Core & Explore API Endpoints** | 14 automated tests in `tests/test_api.py` and `tests/test_explore_api.py` | None | Not done |
| **Drop-Your-Data Feature** | 34 passing tests (`tests/dropbox/` + `tests/test_dropbox_api.py`) + `scripts/acceptance_dropbox.py` (held-out accuracy: 89.00% on 300 rows, 88.70% on 1,000 rows) | None | Not done |
| **Dashboard UI** | 4 passing AppTest tests (`tests/test_dashboard.py`, `tests/test_dashboard_v12.py`) | None | Not done |
