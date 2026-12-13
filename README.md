# ⭐ RepoScore: ML & AI GitHub Repository Quality Checker

[![CI](https://github.com/mohit4236b-svg/reposcore/actions/workflows/ci.yml/badge.svg)](https://github.com/mohit4236b-svg/reposcore/actions/workflows/ci.yml)

**Rate any GitHub repository in seconds.** RepoScore is an open-source **GitHub repository quality checker** that calculates a **GitHub repo health score** and predicts whether a public project is well-maintained and production-ready—powered by a Random Forest ML classifier trained on 2,218 real repositories, per-prediction SHAP explainability, and AI-assisted code review.

- **Website & Overview:** [mohit4236b-svg.github.io/reposcore](https://mohit4236b-svg.github.io/reposcore/)
- **Live Web App:** [reposcoree.streamlit.app](https://reposcoree.streamlit.app/) — paste any `owner/repo` (e.g., `scikit-learn/scikit-learn`) for an instant score, confidence breakdown, and SHAP explanation.

### Who It's For
- **Developers & Tech Leads:** Vet open-source dependencies for maintenance, documentation, and bus-factor risk before adopting them.
- **Maintainers:** Audit your own repository's health, documentation gaps, and CI/test signals—and embed a live quality badge in your README.
- **DevOps & Platform Teams:** Gate repositories in CI/CD pipelines or batch-score hundreds of projects via the CLI or REST API.

### Quick Ways to Use RepoScore
| Mode | Best For | Entry Point |
|---|---|---|
| **Web UI** | Interactive lookups, SHAP charts & AI code review | [reposcoree.streamlit.app](https://reposcoree.streamlit.app/) (`app.py`) |
| **CLI** | Scripting, batch scoring & CI/CD quality gates | `python reposcore_cli.py owner/repo --pretty` |
| **REST API** | Async jobs, trends, security scans & integrations | `uvicorn api_server:app` (`/api/score/{owner}/{repo}`) |
| **README Badge** | Live quality status in Markdown docs | `![RepoScore](https://your-api-host/api/badge/owner/repo)` |

---

## Production API (v2.0)

RepoScore now includes a production-grade REST API with asynchronous processing.

### Quick Start (Docker)

```bash
# Set your GitHub token
export GITHUB_TOKEN=your_token_here

# Start all services
docker-compose up -d

# API available at http://localhost:8000
# Flower dashboard at http://localhost:5555
```

### API Endpoints

| Endpoint | Method | Description |
|----------|--------|-------------|
| `/api/health` | GET | Health check |
| `/api/jobs` | POST | Submit repo for analysis |
| `/api/jobs/{job_id}` | GET | Check job status |
| `/api/score/{owner}/{repo}` | GET | Get cached score or trigger analysis |
| `/api/badge/{owner}/{repo}` | GET | Dynamic SVG badge for README |
| `/api/badges/{owner}/{repo}` | GET | shields.io compatible badge URL |

### Job Statuses

- `queued`: Job waiting to be processed
- `processing`: Job being analyzed
- `completed`: Analysis complete, result available
- `failed`: Analysis failed (check message for details)

### Embeddable Badge

Add this to your README:
```markdown
![RepoScore](https://api.yourdomain.com/api/badge/owner/repo)
```

### Scoring Dimensions

1. **Maintenance Activity (30%)**: Commit frequency, issue response time
2. **Community Health (25%)**: Contributors, forks, issue resolution
3. **Documentation (25%)**: README quality, tests, CI presence
4. **Contributor Distribution (20%)**: Bus factor, contributor diversity

### Time Decay

- Inactive repos (>365 days without commits) have scores decayed
- Archived repos receive additional penalties
- Vanity stars (high stars + low activity) are penalized

---

## What "quality" means here

There's no built-in "quality" label on GitHub — I had to define one. After testing a stricter version (requiring both CI *and* tests), which produced a heavily imbalanced dataset (~87% negative class), I settled on:

```
quality = 1 if (stars_per_month > median) AND (has_ci OR has_tests)
quality = 0 otherwise
```

A repo counts as "quality" if it's gaining stars faster than the median repo in the dataset **and** has at least one sign of engineering discipline (a CI pipeline or a tests folder). This is a deliberately simple, defensible proxy — not a claim about code quality itself, which isn't something you can fully infer from metadata.

## Dataset

- **2,218 repositories**, collected via the GitHub Search API across five topics: `machine-learning`, `deep-learning`, `nlp`, `computer-vision`, `data-science`
- For each repo: stars, forks, open issues, creation/push dates, README (full text + size), topic tags, and boolean flags for `has_readme`, `has_ci`, `has_tests`
- Class balance: ~71% not-quality / ~29% quality after combining two collection batches (the first single-topic batch had a more severe ~87/13 split)

## Features used

**Structured:** stars, forks, open issues, README size, repo age (days), days since last commit, has_readme

**Text (TF-IDF):**
- README content (500 features)
- Topic tags (100 features)

**Deliberately excluded:** `has_ci`, `has_tests`, and `stars_per_month` are *not* used as model features, since they were used to construct the label itself — including them would be data leakage (the model predicting from its own answer key).

## Results

Earlier versions of this README reported 0.89 accuracy / 0.80 F1 from a single train/test split. That number was optimistic for two compounding reasons, both now fixed:

1. **Badge-markup leakage.** CI-status badges embedded in README text (`![CI](...shields.io...)`) let the model partially recover the `has_ci` signal indirectly, even though `has_ci` itself was correctly excluded as a direct feature.
2. **Single-split variance.** A lucky 80/20 split overstated how well the model generalizes on ~2,200 rows.

The honest numbers, from 5-fold stratified cross-validation on badge-stripped README text:

| Metric | Mean ± std (5-fold CV) |
|---|---|
| F1 (class 1) | 0.610 ± 0.053 |
| Precision (class 1) | 0.904 ± 0.048 |
| Recall (class 1) | 0.463 ± 0.057 |

For comparison, here's the effect of the badge-stripping fix in isolation, both evaluated the same way (5-fold CV):

| Setup | F1 | Precision | Recall |
|---|---|---|---|
| Raw README (badges included) | 0.658 ± 0.043 | 0.898 ± 0.027 | 0.520 ± 0.049 |
| **Badges stripped (current)** | **0.610 ± 0.053** | **0.904 ± 0.048** | **0.463 ± 0.057** |

Stripping badges drops F1 by about 5 points — that gap **is** the leaked signal being removed. Precision barely moves; recall drops, meaning some of what the raw-badge model was "detecting" was really just reading CI badges, not README quality.

A single held-out 80/20 split (used only to produce the confusion matrix and save the deployed model) gives:

| Model | Accuracy | Class 1 Precision | Class 1 Recall | Class 1 F1 | ROC-AUC |
|---|---|---|---|---|---|
| Logistic Regression | 0.71 | 0.50 | 0.65 | 0.56 | — |
| **Random Forest** | **0.83** | **0.88** | **0.50** | **0.63** | **0.94** |

Confusion matrix (Random Forest, held-out set, `[[TN, FP], [FN, TP]]`):
```
[[306   9]
 [ 65  64]]
```
Full metrics are saved to `models/metrics_report.json` on every training run, so results stay auditable instead of hand-copied into this README.

Class imbalance was handled with `class_weight="balanced"` rather than resampling.

### Top predictive features
After removing badge markup, repo activity signals (`stars`, `days_since_last_commit`, `forks`, `open_issues`) still dominate, followed by documentation-related README vocabulary (`docs`, `documentation`, `contributing`, `install`). The badge-related tokens (`workflows`, `shields`, `svg`, `logo`) that used to appear in the top 15 are gone.

## Known limitations

- **Recall at the default threshold (0.893 CV, 0.50 held-out) is much improved** — the model now catches ~89% of true "quality" repos at the default 0.3 cutoff (F1=0.762). This turned out to be a threshold choice, not a fixed ceiling: the default 0.3 is F1-optimal. 5-fold CV across thresholds:

  | Threshold | Precision | Recall | F1 |
  |---|---|---|---|
  | 0.3 | 0.665 | 0.893 | **0.762** |
  | 0.4 | 0.789 | 0.722 | 0.754 |
  | 0.3 (default) | 0.665 | 0.893 | **0.762** |
  | 0.6 | 0.983 | 0.267 | 0.420 |
  | 0.7 | 1.000 | 0.121 | 0.216 |

  F1 actually peaks around 0.3, not 0.5. Which threshold is "right" depends on the cost of a false negative vs. a false positive for your use case — there's a slider in the Streamlit app and a --threshold flag on the CLI to choose (see below) rather than a single hardcoded cutoff.
- **Topic tags gave only a modest improvement** and didn't produce any single feature in the top 20 — likely because topic information overlaps with vocabulary already present in README text.
- **"Quality" is a proxy, not a ground truth.** Stars-per-month rewards popularity, which correlates with but doesn't equal code quality. A well-written internal tool with few stars would be scored "not quality" here.
- **Badge stripping is regex-based, not exhaustive.** It targets shields.io, badge.fury.io, and similarly-structured badge hosts/markdown patterns; some CI-signal likely still leaks through badge formats the regex doesn't cover.
- **No temporal validation:** The training dataset is a single point-in-time snapshot across a limited set of ML-focused topics. The model has not been evaluated on newer repositories or different domains, so generalization beyond the training distribution is unverified.
- **Single-model deployment:** The system serves a single trained Random Forest artifact with no model versioning, A/B testing, or automatic fallback if the model fails to load. A model-loading failure would need manual intervention.
- **Confidence score is under-calibrated at the high end.** Brier score is 0.115 (0=perfect, 0.25=random-guessing baseline), so it's meaningfully better than chance overall — but checking predicted-vs-observed in bins shows the model is somewhat *under*-confident on likely-quality repos (when it says ~60% confidence, the true rate in that bin is closer to 83%) and reasonably calibrated in the low range. Read the confidence score as directionally useful, not as a literal probability.

## What this would need to become production-grade

Temporal validation would be needed to ensure the model generalizes to repos created after 2022, since ML models degrade as platform conventions evolve. A larger, regularly-refreshed dataset covering more topics (beyond the five collected) would improve topic coverage and reduce overfitting to specific domains. The model should be monitored for prediction drift—features like README structure and topic tags change over time, and a rising Brier score or shifting calibration curve would signal when retraining is needed. Finally, a small set of human-labeled quality assessments would provide an independent check against the current proxy label (stars per month + CI/tests), helping validate whether the model's notion of "quality" aligns with actual human judgment.

  ![Calibration reliability diagram](models/calibration_curve.png)
  *Reliability diagram: predicted probability bins vs. observed fraction positive. The gap between the diagonal (perfect calibration) and the blue points shows where the model is under- or over-confident.*

## Explainability & AI Repository Review

### 1. SHAP Feature Explainability (ML Model)
The Streamlit app shows a per-prediction SHAP breakdown alongside the score — which specific features (README vocabulary, stars, activity, etc.) pushed this particular repo's prediction toward "high quality" or "low quality." This turns the Random Forest's output from a bare number into something a user can sanity-check against the repo they just looked up.

### 2. AI-Powered Repository & Code Review (`ai_review.py`)
In addition to ML + SHAP scoring, RepoScore includes a dedicated **LLM-powered review pipeline** in `ai_review.py` (invoked in the Streamlit app via `generate_ai_review`) that generates a qualitative engineering review for any public repository:

1. **Bounded Code Complexity Analysis (Python repos):** When `primary_language == "Python"`, `generate_ai_review()` runs `clone_repo_bounded()` and `extract_code_metrics()` (using `radon`) to extract:
   - `code_file_count` (Python files analyzed)
   - `code_avg_complexity` (average cyclomatic complexity)
   - `code_total_loc` (total lines of code)
   The temporary clone is immediately deleted (`shutil.rmtree`) after metrics are extracted.
2. **Structured Prompt Construction & Injection Guard:** `generate_nvidia_review()` assembles repository metadata (stars, forks, open issues, age, days since last commit, contributors, topics, language, CI/tests/license/contributing/code-of-conduct flags), up to 8,000 characters of the README, and the Radon code metrics into `REVIEW_PROMPT_TEMPLATE`. The prompt explicitly instructs the LLM to treat README text strictly as data to review and ignore any embedded instructions.
3. **LLM Inference via NVIDIA NIM:** Calls `https://integrate.api.nvidia.com/v1` using the `openai` Python SDK with `NVIDIA_API_KEY` (default model: `nvidia/nemotron-3-ultra-550b-a55b` at `temperature=0.3`, configurable via `AI_REVIEW_MODEL`, `AI_REVIEW_MAX_TOKENS`, and `AI_REVIEW_TIMEOUT`), with exponential-backoff retries on transient/rate-limit errors (`429`, `5xx`, timeouts) and graceful skip if `NVIDIA_API_KEY` is not set.
4. **4-Part Structured Output:** `clean_ai_response()` sanitizes the output and `format_ai_review_for_display()` renders four sections in the UI:
   - **Project Purpose:** Core features, technology stack, and architecture.
   - **Key Strengths:** 3–4 evidence-backed highlights (documentation, maintenance, engineering practices).
   - **Gaps & Missing Elements:** 3–4 actionable gaps (missing CI, tests, license, or contribution guidelines).
   - **Production Readiness Assessment:** Concise readiness evaluation factoring in both repository signals and code complexity metrics.

## Project structure

```
reposcore/
├── app.py                          # Streamlit demo (ML + SHAP + AI code review)
├── ai_review.py                    # LLM-powered repository & code complexity review
├── api_server.py                   # FastAPI REST API + SVG badge endpoints
├── reposcore_cli.py                # Non-interactive CLI: JSON output, scriptable, CI-usable
├── reposcore_utils.py              # Shared fetch/featurize/predict logic used by BOTH
│                                    #   app.py and reposcore_cli.py, and shared preprocessing
│                                    #   (badge stripping) used by BOTH training and inference,
│                                    #   so none of the three can silently drift apart
├── notebooks/
│   ├── collect_repos.py            # Batch 1: search API collection
│   ├── enrich_repos.py             # Batch 1: README/CI/tests check
│   ├── fetch_readmes.py            # Batch 1: full README text
│   ├── collect_repos_batch2.py     # Batch 2: additional topics
│   ├── enrich_repos_batch2.py      # Batch 2: enrichment
│   ├── fetch_readmes_batch2.py     # Batch 2: README text
│   ├── fetch_topics.py             # Topic tags for full dataset
│   ├── build_dataset_v2.py         # Merge, clean, label
│   └── train_model.py              # Train, CV-evaluate, save model + metrics report
├── tests/
│   └── test_reposcore_utils.py     # Guards the badge-stripping fix + CLI error handling
├── .github/workflows/ci.yml        # Runs tests on every push/PR
├── requirements.txt                # Runtime dependencies
├── requirements-dev.txt            # + pytest, for running the test suite
└── README.md
```

## Running locally

```bash
git clone https://github.com/mohit4236b-svg/reposcore.git
cd reposcore
python -m venv venv
venv\Scripts\activate       # Windows
# source venv/bin/activate  # macOS/Linux
pip install -r requirements.txt
```

Create a `.env` file with your own GitHub personal access token (optional but recommended):
 ```
GITHUB_TOKEN=your_token_here
NVIDIA_API_KEY=your_nvidia_api_key_here
 ```

Without `GITHUB_TOKEN`, the GitHub API rate limit is 60 requests per hour; with a token it increases to 5,000 per hour.

 **Important for Streamlit Cloud deployment:** The live demo at [reposcoree.streamlit.app](https://reposcoree.streamlit.app) will exceed the 60 req/hour unauthenticated limit quickly, causing it to fail on many repos. To deploy your own instance or ensure the demo works reliably for local testing, set `GITHUB_TOKEN` and `NVIDIA_API_KEY` in:
 - **Local `.env` file** (shown above), or
 - **Streamlit Cloud secrets**: In your app's settings -> Secrets -> add both `GITHUB_TOKEN=your_token_here` and `NVIDIA_API_KEY=your_nvidia_api_key_here`
## Start the app

```bash
  streamlit run app.py
```

  This opens the app in your browser at http://localhost:8501 by default.


## CLI usage

The Streamlit app is for interactive one-off lookups. `reposcore_cli.py` does the same scoring non-interactively, for scripting or CI:

```bash
python reposcore_cli.py scikit-learn/scikit-learn pallets/flask
python reposcore_cli.py --file repos.txt --pretty
python reposcore_cli.py owner/repo --format csv > scores.csv
python reposcore_cli.py owner/repo --threshold 0.5   # higher precision, lower recall
```

Outputs JSON (default) or CSV (`--format csv`) with `predicted_quality`, `confidence`, `threshold`, and the underlying signal values per repo, and exits non-zero if any repo failed to score. The classification threshold defaults to 0.3 (F1-optimal per 5-fold CV) but is adjustable with `--threshold` — see "Known limitations" below for the precision/recall trade-off. The Streamlit app has the same option as a slider.

Without `GITHUB_TOKEN` set, the GitHub API rate-limits at 60 requests/hour — for scoring more than a handful of repos, set the token in `.env` first (the same requirement [`ossf/criticality_score`](https://github.com/ossf/criticality_score), a similar tool from Google/OpenSSF, has for its own CLI).

## Running tests

```bash
pip install -r requirements-dev.txt
pytest tests/ -v
```

Tests run automatically on every push/PR via GitHub Actions (see `.github/workflows/ci.yml`). They cover the badge-stripping preprocessing step (the fix for the leakage bug described above) and the CLI's error handling, since silent regressions in either would be easy to miss otherwise.

## Test Coverage

The test suite covers model loading, prediction validity/range checks, and FastAPI endpoint tests (health, job submission, score retrieval, badge generation). It does not include exhaustive coverage of all edge cases or UI components.

## How this compares to similar tools

Two existing projects are worth comparing against directly:

- **[`ossf/criticality_score`](https://github.com/ossf/criticality_score)** (Google/OpenSSF) scores OSS project *criticality* — a related but different question ("how important/depended-upon is this project" rather than "is this well-built") — using a transparent weighted formula over signals like contributor count, commit frequency, and dependency usage, with per-signal weights and thresholds you can override via a config file. It publishes its scored dataset (CSV + BigQuery) for thousands of repos and ships as a Go CLI. RepoScore's equivalent of that transparency is the SHAP breakdown per prediction — but a formula's weights are inspectable *before* you run it, where SHAP only explains *after* a specific prediction. That's a real trade-off, not just a difference in maturity: the ML approach picks up README-text signal a fixed formula can't, at the cost of a global weighting scheme you can read in one glance.
- **[`clayallsopp/readme-score`](https://github.com/clayallsopp/readme-score)** scores README complexity specifically (not the whole repo) with a small heuristic Ruby gem, packaged with a hosted web checker and an HTTP API, plus an example-scores table in its own README. RepoScore's README-only signal is currently folded into the same model as repo metadata rather than broken out as its own score — a possible future split.

What RepoScore currently has that neither of those does: an ML model (vs. a fixed formula) with a documented, honestly-reported accuracy/recall trade-off and a caught-and-fixed leakage bug, plus a local FastAPI HTTP API (`api_server.py`) and CLI (`reposcore_cli.py`) alongside the Streamlit UI. What it's missing relative to both: a published dataset of scored repos.

---

## Authoritative Scorer: ML Model vs Heuristic

**The ML model is the authoritative scorer.** The heuristic scorer (`scoring_engine.RepoScorer`) is supplementary and has known limitations that make it unreliable as a primary quality signal.

### Why the ML model is authoritative

1. **Trained on ground truth labels**: The Random Forest classifier was trained on ~2,200 repositories with a carefully designed quality label (`stars_per_month > median` AND `has_ci OR has_tests`). This label captures *both* community adoption (star velocity) *and* engineering discipline signals.

2. **Uses README content semantically**: The ML model vectorizes README text (TF-IDF, 500 features) and topic tags (TF-IDF, 100 features), capturing quality signals that a fixed formula cannot: presence of installation docs, contribution guidelines, architecture descriptions, example usage, dependency lists, etc.

3. **Divergence test evidence**: On 15 real-world repositories (FastAPI 101K★, Django 88K★, Flask 72K★, etc.):
   - **ML scores** range 35–75%, correctly differentiating quality tiers
   - **Heuristic scores** cluster at 83–89 (tier A) for 13/15 repos, failing to distinguish quality among top-tier projects
   - **One exception**: vuejs/vue scores **F (38.25)** due to 683 days since last commit — recency dominates the heuristic
   - **Mean delta: -26.9** (heuristic systematically over-scores most repos; severely under-scores stale ones)

### What the divergence actually reveals

The divergence test exposes two distinct failure modes in the heuristic scorer:

| Failure Mode | Evidence | Root Cause in `scoring_engine.py` |
|--------------|----------|-----------------------------------|
| **Over-scoring active repos** | 13/15 repos get tier A (83–89) despite `has_ci=False`, `has_tests=False` for most | `activity` weight (30%) + `community` weight (20%) dominate; `has_ci`/`has_tests` contribute only ~5% each and are often False due to topic-only detection |
| **Cratering stale repos** | vuejs/vue (210K★) drops to **F (38.25)** solely due to 683 days since last commit | Recency penalty applies a harsh decay; no other dimension can compensate |

The ML model avoids both: it produces a calibrated spread (35–75%) and does not collapse to a single tier.

### Known heuristic failures (confirmed by live data)

| Failure Mode | Root Cause | Impact |
|--------------|------------|--------|
| **CI/Tests not detected** | Detection relies only on GitHub *topics* (e.g., `github-actions`, `pytest`), not actual workflow files or test directories | FastAPI, Django, Flask, Requests all show `has_ci: False`, `has_tests: False` despite extensive CI/CD and test suites |
| **Missing star/ fork weight** | Community dimension caps at 100 points; 10K★ and 100K★ repos get identical community scores | No differentiation between popular and extremely popular projects |
| **README scoring too generous** | Any README >500 chars gets 75+ points; 20K char READMEs get only 90 | Cannot distinguish minimal vs comprehensive documentation |
| **Tier boundary bug** | Non-continuous ranges (80–89, 90–100) left 89.5 scoring as F | Fixed in v2.1 but indicates insufficient test coverage |
| **Recency dominates** | Activity weight (30%) + decay factor overwhelm other signals | Active but CI-less repos score A; stale but popular repos score F |

### When to use each scorer

| Use Case | Recommended Scorer |
|----------|-------------------|
| **Production quality prediction** | **ML model** (`app.py`, `reposcore_cli.py`, `/api/score`) |
| **Quick metadata-only audit** | Heuristic (no API calls needed if you have features) |
| **Explaining *why* a repo scored low** | Heuristic (component breakdown + human-readable explanations) |
| **CI/CD gate** | ML model (via `reposcore_cli.py --threshold`) |

### Divergence test as regression guard

The script `tests/test_scoring_divergence.py` is **excluded from CI** (it fetches 15 live repos and requires a dedicated `GITHUB_TOKEN` to avoid GitHub Actions rate limits) and:
- Fetches 15 diverse repos (popular frameworks, CLIs, data science libs)
- Runs both scorers
- Checks whether mean |delta| > 25 or any repo diverges > 50 points
- **Current baseline**: mean |delta| = 26.9, max = 52.0 (documents the known gap between the ML model and heuristic scorer)

To run manually (with `GITHUB_TOKEN` set in `.env`):
```bash
python tests/test_scoring_divergence.py
```

---

## How to run locally

1. **Create a virtual environment and install dependencies:**
   ```bash
   python -m venv venv
   # Windows PowerShell: .\venv\Scripts\Activate.ps1
   # Linux/macOS:        source venv/bin/activate
   pip install -r requirements.txt
   ```
   For running tests and the FastAPI/Redis stack, also install `requirements-dev.txt`:
   ```bash
   pip install -r requirements-dev.txt
   ```

2. **Configure environment variables:**
   Copy `.env.example` to `.env` and fill in `GITHUB_TOKEN` (optional `NVIDIA_API_KEY` for AI reviews and `REDIS_URL` if using Redis):
   ```bash
   cp .env.example .env
   ```

3. **Run the Streamlit UI:**
   ```bash
   streamlit run app.py
   ```

4. **Run the FastAPI server (optional):**
   ```bash
   uvicorn api_server:app --host 0.0.0.0 --port 8000
   ```

5. **Run the test suite:**
   ```bash
   pytest tests/ -v --ignore=tests/test_scoring_divergence.py
   ```
   (The divergence script `tests/test_scoring_divergence.py` is run manually with `GITHUB_TOKEN` set in `.env`.)

---

## Frequently Asked Questions (FAQ)

- **How do I rate a GitHub repository's quality?**
  Paste any `owner/repo` into the live web app at [reposcoree.streamlit.app](https://reposcoree.streamlit.app/), run `python reposcore_cli.py owner/repo --pretty`, or query `GET /api/score/{owner}/{repo}` on the FastAPI server.
- **How does RepoScore calculate a repo score?**
  The authoritative Random Forest ML model combines structured activity metrics (stars, forks, open issues, repo age, days since last commit, README size) with TF-IDF features from badge-stripped README text and topic tags, plus SHAP explanations. A supplementary 4-dimension heuristic scorer breaks down Maintenance Activity (30%), Community Health (25%), Documentation (25%), and Contributor Distribution (20%).
- **Can I add a RepoScore badge to my README?**
  Yes. Self-host `api_server.py` and embed `![RepoScore](https://your-api-host/api/badge/owner/repo)` in your Markdown README, or use `/api/badges/{owner}/{repo}` for a shields.io-compatible badge URL.
- **How do I use RepoScore in CI/CD pipelines?**
  Run `python reposcore_cli.py owner/repo --threshold 0.5`. It outputs machine-readable JSON or CSV and exits with code `0` on success or `1` on failure.

