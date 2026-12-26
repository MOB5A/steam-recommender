# Steam Game Recommender

**Ramazan Sharapatdin · ID 230183028**

A content-based recommender for Steam games. Given a game you like, or a few games you have rated, it ranks the most similar titles out of 92,423 games using TF-IDF text representations over genres, tags and names, a structured KNN over multi-hot and numeric features, and weighted hybrid scorers with supervised (LightGBM) and neural (MLP) rerankers.

The project ships as three executed notebooks, a native PySide6 desktop application with a Windows `.exe` build, and a legacy Streamlit interface.

---

## Contents

- [Overview](#overview)
- [Dataset](#dataset)
- [Pipeline](#pipeline)
- [Models and results](#models-and-results)
- [Visualizations](#visualizations)
- [Desktop application](#desktop-application)
- [Legacy Streamlit application](#legacy-streamlit-application)
- [Installation](#installation)
- [Running the notebooks](#running-the-notebooks)
- [Project structure](#project-structure)
- [Tests](#tests)
- [AI tools acknowledgment](#ai-tools-acknowledgment)
- [License](#license)

---

## Overview

Steam metadata is mostly short, noisy text: genres, user tags, names and descriptions. The core of the system is therefore NLP feature extraction — TF-IDF over tags, genres and names, latent semantic analysis (LSA) and token-level name matching — combined with structured features and learned quality signals.

The application answers two questions:

1. **Similar-game mode** — "Give me 10 games like this one." Pick a game, get the top 20 recommendations from the selected model.
2. **For You mode** — "Recommend based on what I've rated." Rate games from 1 to 10; the app aggregates candidates weighted by `(rating − 5.5)` across all rated games.

Five models are exposed in the UI:

- **Hybrid Quality** (default) — similarity plus quality-weighted scoring
- **Hybrid Balanced** — middle ground between content and quality
- **Hybrid Content** — similarity-first, niche-exploration friendly
- **Supervised LightGBM Reranker** — predicted quality replaces the raw rating
- **MLP Neural Reranker** — neural alternative to the LightGBM reranker

---

## Dataset

| | |
|---|---|
| Source | Steam Games Dataset — [Kaggle / FronkonGames](https://www.kaggle.com/datasets/fronkongames/steam-games-dataset) |
| Raw format | JSON → CSV via [Adrian124 notebook](https://www.kaggle.com/code/adrian124/converting-from-json-to-csv-format-steam-games) → Parquet |
| Raw rows | 97,410 games × 43 columns |
| Cleaned rows | **92,423 games × 32 columns** (no missing values) |
| Runtime table | 92,423 × 17 slim columns, zstd parquet (31.4 MB) |

The two large data files (`games.parquet`, 108 MB; `games_clean_featured.parquet`, 213 MB) are hosted on Google Drive and can be downloaded with `python data/download_data.py`. The slim runtime table `app/games_app_table.parquet` (31.4 MB) is committed to the repository.

---

## Pipeline

```
Steam Games Dataset (JSON)
   ↓
Adrian124 JSON-to-CSV converter → 410 MB CSV
   ↓
pandas → games.parquet (108 MB)
   ↓
Notebook 1: Cleaning (drop 14 columns, 5 row-level cleaning steps)
   ↓ 92,423 × 32 → games_clean_featured.parquet
   ↓
Notebook 2: EDA (10 sections, interactive Plotly charts, modelling decisions)
   ↓
Notebook 3: 11 models, IR + composite evaluation, 70/15/15 reranker split
   ↓ app/*.joblib, *.npz, *.txt, games_app_table.parquet, model_metadata.json
   ↓
Desktop app (PySide6, native .exe) + legacy Streamlit app
```

All three notebooks were executed end-to-end on Kaggle (Python 3.13, CPU): notebook 1 in 59 s, notebook 2 in 24 s, notebook 3 in 845 s. The executed copies with outputs are stored in `notebooks/`.

---

## Models and results

### Evaluation protocol

Each model is evaluated on the same 350-query sample. For every query the top-10 recommendations are compared with a **proxy relevance judgement** derived from the game's own tags: a recommended game is relevant when it shares **at least 3 tags** with the query game **and** the tag Jaccard similarity is **≥ 0.5** (`MIN_RELEVANT_SHARED_TAGS = 3`, `MIN_RELEVANT_TAG_JACCARD = 0.5`). On top of the relevance set the notebook reports standard IR metrics — **precision@10**, **recall@10**, **NDCG@10** — together with the project's own diagnostics: tag overlap, tag recovery, quality@10, quality guardrail@10, diversity@10 and name similarity.

The composite selection score is:

`S = 0.25·overlap + 0.20·tag_rec + 0.20·guardrail + 0.15·quality + 0.12·diversity + 0.03·name − latency_penalty`

### Full leaderboard (sorted by composite selection score)

| Model | P@10 | R@10 | NDCG@10 | overlap@10 | tag_rec@10 | quality@10 | guardrail@10 | latency | **Score** | Selectable |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|:---:|
| **09 Hybrid Quality**       | 0.366 | 0.253 | 0.479 | 0.471 | 0.957 | **0.849** | **0.366** | 117 ms | **0.569** | ✅ |
| **08 Hybrid Balanced**      | 0.377 | 0.261 | 0.490 | 0.475 | 0.955 | 0.835 | 0.305 | 119 ms | 0.554 | ✅ |
| **11 MLP Reranker**         | 0.369 | 0.259 | 0.489 | 0.472 | 0.954 | 0.827 | 0.294 | 118 ms | 0.550 | ✅ |
| **10 Supervised LightGBM**  | 0.379 | 0.260 | 0.495 | 0.476 | 0.955 | 0.828 | 0.287 | 118 ms | 0.550 | ✅ |
| **07 Hybrid Content**       | 0.387 | 0.281 | 0.514 | 0.478 | 0.956 | 0.826 | 0.271 | 117 ms | 0.547 | ✅ |
| 03 Genre+Tag+Name TF-IDF    | 0.384 | 0.296 | 0.518 | 0.475 | 0.953 | 0.814 | 0.197 | 59 ms | 0.536 | ❌ |
| 02 Genre+Tag TF-IDF         | **0.437** | **0.318** | **0.589** | **0.510** | 0.948 | 0.808 | 0.193 | 56 ms | 0.535 | ❌ |
| 06 Structured KNN           | 0.234 | 0.112 | 0.299 | 0.390 | 0.870 | 0.805 | 0.275 | 56 ms | 0.516 | ❌ |
| 05 LSA-100 Cosine           | 0.138 | 0.086 | 0.181 | 0.329 | 0.880 | 0.821 | 0.219 | 49 ms | 0.505 | ❌ |
| 01 Tags TF-IDF              | 0.270 | 0.165 | 0.351 | 0.417 | 0.872 | 0.803 | 0.143 | 56 ms | 0.489 | ❌ |
| 04 Metadata+Name TF-IDF     | 0.122 | 0.104 | 0.178 | 0.292 | 0.880 | 0.822 | 0.167 | 583 ms | 0.447 | ❌ |

**Reading the results.** The pure TF-IDF baselines (02, 03) get the highest tag-based IR scores because they optimise tag similarity directly, but they surface many low-evidence games (guardrail ≤ 0.20). The hybrid models trade a small amount of tag relevance for a much stronger quality guardrail: **Hybrid Quality** has the best composite score (0.569) and the highest quality@10 (0.849), so it is the default model. The rerankers (LightGBM, MLP) improve over the raw baselines but do not beat the hand-weighted Hybrid Quality on the composite score; they stay selectable because they produce noticeably different rankings and are useful for comparison.

### Reranker training (70 / 15 / 15 split)

The supervised and neural rerankers predict `bayes_rating` from LSA-100 features, genre/tag multi-hot vectors and 15 scaled numeric features. Both use a stratified 70% train / 15% validation / 15% test split; the validation split selects the best regressor and the test split is reported once.

| Reranker | Split (train / valid / test) | Valid MAE | Valid RMSE | Valid R² | Test MAE | Test RMSE | Test R² |
|---|---|---:|---:|---:|---:|---:|---:|
| LightGBM (selected) | 24,500 / 5,250 / 5,250 | **0.0348** | **0.0581** | **0.381** | **0.0364** | **0.0611** | **0.403** |
| HistGradientBoosting | 24,500 / 5,250 / 5,250 | 0.0350 | 0.0588 | 0.366 | 0.0363 | 0.0611 | 0.402 |
| ElasticNet | 24,500 / 5,250 / 5,250 | 0.0413 | 0.0647 | 0.233 | 0.0431 | 0.0678 | 0.263 |
| Ridge | 24,500 / 5,250 / 5,250 | 0.0425 | 0.0652 | 0.219 | 0.0441 | 0.0681 | 0.258 |
| MLP (128, 64) | 21,000 / 4,500 / 4,500 | 0.0508 | 0.0742 | 0.060 | 0.0516 | 0.0755 | 0.057 |

LightGBM is the best supervised reranker (test R² 0.40). The MLP reranker underfits the quality target (test R² 0.06) but still improves the ranking when blended into the hybrid score, because its predictions are used as a relative quality signal rather than as an absolute rating.

---

## Visualizations

All figures are generated by the project notebooks from the project's own results (`figures/`):

| Figure | What it shows |
|---|---|
| [`figures/model_comparison.png`](figures/model_comparison.png) | Composite selection score and IR metrics (NDCG@10, precision@10) for all 11 models |
| [`figures/supervised_models_comparison.png`](figures/supervised_models_comparison.png) | Validation/test MAE and R² of the four supervised rerankers |
| [`figures/mlp_loss_curve.png`](figures/mlp_loss_curve.png) | MLP training loss and validation R² per epoch |
| [`figures/error_analysis.png`](figures/error_analysis.png) | Per-query NDCG@10, tag recovery, guardrail and tag-Jaccard distributions for Hybrid Quality |
| [`figures/output_*.png`](figures/) | Static exports of the EDA charts (the executed notebook 2 contains the interactive Plotly versions) |

![Model comparison](figures/model_comparison.png)

![Error analysis](figures/error_analysis.png)

---

## Desktop application

The main interface is a native **PySide6** desktop application (`app/desktop/`). It loads the exported artifacts with **numpy + pandas only** — no scikit-learn, scipy, LightGBM or pyarrow at runtime — and runs fully offline (only game images are fetched from the Steam CDN).

The window has a top bar with the four pages (Browse, For You, My Ratings, Leaderboards) and a Steam sign-in button. The interface uses a dark warm theme with amber accents and the Barlow Condensed display font (bundled under the SIL Open Font License).

| | |
|---|---|
| ![Browse](app_pics/MainMenu.jpg) | ![Search](app_pics/Searching.png) |
| **Browse** — search, filters, game cards | **Searching** — live name search |
| ![Profile](app_pics/GameProfileandRating.png) | ![Models](app_pics/RecommendationModels.png) |
| **Game profile** — metadata, tags, screenshots, 1–10 rating | **Recommendation models** — model selector and filters |
| ![For You](app_pics/ForYouPage.png) | ![My Ratings](app_pics/MyRatingsPage.png) |
| **For You** — personal recommendations from rated games | **My Ratings** — manage ratings, open games |
| ![Leaderboards](app_pics/Leaderboards.png) | |
| **Leaderboards** — all 11 models and the selectable top five | |

### Features

- **Browse** — search 92,423 games by name, filter by genre, tag, platform, free-only, minimum reviews, minimum Bayesian rating and maximum price.
- **Game profile** — header image, screenshots, genres, tags, description, metrics and a 1–10 rating control.
- **Recommendations** — five selectable models, 5–50 results, optional filters (min reviews, min Bayes rating, max price, free only, platforms).
- **For You** — aggregated recommendations from all rated games weighted by `(rating − 5.5)`; optionally includes the imported Steam library as 7/10.
- **My Ratings** — list of rated games with quick open/remove actions.
- **Leaderboards** — full 11-model leaderboard and the selectable top five.
- **Optional Steam sign-in** — see [Steam sign-in and privacy](#steam-sign-in-and-privacy).

### Run from source

```bash
cd app
pip install -r requirements-desktop.txt
python run_desktop.py
```

Useful flags:

```bash
python run_desktop.py --artifacts <folder>   # load artifacts from another folder
python run_desktop.py --smoke-test           # load artifacts, run a sample recommendation, exit
python run_desktop.py --screenshots <folder> # render the six screenshots and exit
```

### Windows executable

The ready-to-run build is attached to the GitHub release: [SteamRecommender v0.1](https://github.com/MOB5A/steam-recommender-ww-reworked/releases/tag/v0.1). Download `SteamRecommender-v0.1-win64.zip`, unpack it and run `SteamRecommender.exe` from the unpacked folder. Keep the `_internal` folder next to the executable — it contains Python, PySide6, numpy, pandas and the model artifacts.

To build it yourself (one-folder PyInstaller build):

```bash
cd app
pip install -r requirements-desktop.txt
pyinstaller --noconfirm --clean steam_recommender.spec
```

Output: `app/dist/SteamRecommender/SteamRecommender.exe` (about **217 MB** for the whole folder). The build is reproducible from `app/steam_recommender.spec`; `dist/` and `build/` are git-ignored.

### Steam sign-in and privacy

Steam sign-in is **optional** — the recommender works fully without it.

- Sign-in uses **Steam OpenID 2.0** ("Sign in through Steam"): the user authenticates on the official Steam website in the system browser. The application never sees or stores the Steam password.
- The app opens a local callback server, shows the login link in a dialog (with "Open in browser" and "Copy link" buttons) and waits up to three minutes. The OpenID assertion is verified server-to-server with `steamcommunity.com/openid/login` (`check_authentication`), protected by a random `state` token; only `openid.*` parameters are forwarded to Steam, and only the resulting SteamID64 is kept, in memory.
- An optional **Steam Web API key** (needed to import the owned-games library) is kept in memory for the current session only. It is never written to disk, never logged and never included in error messages.
- When signed in, 1–10 ratings are saved locally in `%LOCALAPPDATA%/SteamRecommender/ratings/<steamid64>.json` and restored on the next sign-in. Without sign-in ratings live in memory only.
- Without an API key the library import falls back to the public profile games list (works for public profiles).

---

## Legacy Streamlit application

The original browser interface is kept as `app/app.py` and uses the same artifacts:

```bash
cd app
pip install -r requirements.txt
streamlit run app.py
```

Open <http://localhost:8501>. The `NearestNeighbors` indexes are rebuilt from the saved feature matrices at start-up (they are no longer exported).

---

## Installation

### Requirements

- Python 3.10+ (tested with 3.11 locally and 3.13 on Kaggle)
- 8 GB RAM recommended (sparse matrices are held in memory)

### Setup

```bash
git clone https://github.com/MOB5A/steam-recommender-ww-reworked.git
cd steam-recommender-ww-reworked
pip install -r requirements.txt
```

### Download the large data files

Two parquet files exceed GitHub's 100 MB limit and are hosted on Google Drive. Download and verify them with:

```bash
pip install gdown
python data/download_data.py          # downloads games.parquet and games_clean_featured.parquet
python data/download_data.py --check  # verifies MD5 checksums
```

The slim runtime table `app/games_app_table.parquet` (31.4 MB) is committed to the repository.

---

## Running the notebooks

The notebooks are stored **executed** (with outputs) in `notebooks/` and were run end-to-end on Kaggle. To re-run them locally:

```bash
cd notebooks
jupyter lab
```

Run them in order:

1. `01_data_cleaning_feature_preparation.ipynb` — produces `games_clean_featured.parquet`
2. `02_research_data_analysis_eda.ipynb` — EDA and modelling decisions
3. `03_model_experiments_recommender.ipynb` — trains all 11 models, evaluates IR metrics, saves artifacts

Notebook 3 writes every artifact the app needs into `app/` automatically. The notebooks detect the Kaggle input directory (`/kaggle/input/datasets/ramazansharapatdin/steam-games-data/`) and fall back to `../data/` when run locally.

---

## Project structure

```
steam-recommender-ww-reworked/
├── README.md
├── requirements.txt
├── .gitignore
├── LICENSE
│
├── notebooks/                                  # executed on Kaggle, with outputs
│   ├── 01_data_cleaning_feature_preparation.ipynb
│   ├── 02_research_data_analysis_eda.ipynb
│   └── 03_model_experiments_recommender.ipynb
│
├── app/
│   ├── desktop/                                # native PySide6 application
│   │   ├── core.py                             # numpy-only recommender core
│   │   ├── steam_auth.py                       # optional Steam OpenID sign-in
│   │   ├── theme.py                            # palette, QSS, fonts, SVG icons
│   │   ├── widgets.py                          # reusable widgets
│   │   ├── pages.py                            # Browse, For You, My Ratings, Leaderboards
│   │   ├── main_window.py                      # window, top bar, Steam sign-in dialog
│   │   └── main.py                             # entry point, --smoke-test, --screenshots
│   ├── tests/                                  # pytest suite (core + Steam auth)
│   ├── assets/
│   │   ├── app_icon.ico, app_icon.png          # application icon
│   │   └── fonts/                              # Barlow Condensed (OFL)
│   ├── app.py                                  # legacy Streamlit interface
│   ├── run_desktop.py                          # launcher for the desktop app
│   ├── steam_recommender.spec                  # PyInstaller one-folder build
│   ├── games_app_table.parquet                 # 92,423 × 17 slim runtime table (31.4 MB)
│   ├── model_metadata.json                     # hybrid weights, thresholds, IR settings
│   ├── 03_genre_tag_name_tfidf_cosine_feature_matrix.{joblib,npz}
│   ├── 03_genre_tag_name_tfidf_cosine_vectorizer.joblib
│   ├── 06_structured_knn_feature_matrix.{joblib,npz}
│   ├── supervised_lightgbm_reranker.{joblib,txt}
│   ├── mlp_neural_reranker.joblib
│   ├── mlp_neural_reranker_weights.npz
│   ├── genre_binarizer.joblib, tag_binarizer.joblib
│   ├── numeric_scaler.joblib, supervised_numeric_scaler.joblib
│   ├── model_leaderboard.{csv,json}
│   ├── selectable_model_leaderboard.csv
│   ├── requirements.txt                        # legacy Streamlit app
│   └── requirements-desktop.txt                # desktop app + tests + PyInstaller
│
├── data/
│   ├── download_data.py                        # Google Drive downloader + MD5 check
│   └── original.txt                            # source notebook link
│
├── figures/                                    # generated by the notebooks
│   ├── model_comparison.png
│   ├── supervised_models_comparison.png
│   ├── mlp_loss_curve.png
│   ├── error_analysis.png
│   └── output_*.png                            # static EDA chart exports
│
└── app_pics/                                   # desktop app screenshots
    ├── MainMenu.jpg
    ├── Searching.png
    ├── GameProfileandRating.png
    ├── RecommendationModels.png
    ├── ForYouPage.png
    ├── MyRatingsPage.png
    └── Leaderboards.png
```

---

## Tests

```bash
cd app
pip install -r requirements-desktop.txt
pytest
```

The suite (31 tests) covers:

- **Core equivalence** — the numpy-only `desktop/core.py` is compared against an independent scipy/sklearn reference: top-20 cosine neighbours match `scipy.sparse` dot products and `NearestNeighbors(metric="cosine")`, and hybrid scores are recomputed from the metadata weights and quality columns.
- **Recommendation behaviour** — all five selectable models, profile recommendations, filters, search/count, game summaries, unknown IDs.
- **Steam auth** — OpenID URL parameters, SteamID64 parsing, assertion verification with a mocked endpoint, callback server (valid/invalid state, 404), rating round-trip, and a check that the API key never reaches disk.
- **CLI smoke test** — `--smoke-test` loads the artifacts and returns a recommendation.

Tests use the artifacts in `app/` by default; set `STEAM_RECOMMENDER_ARTIFACTS=<folder>` to point them elsewhere.

---

## AI tools acknowledgment

AI tools (DeepSeek V4.1 Flash) were used to support the project development: refactoring the notebooks, implementing the PySide6 desktop application, writing tests and documentation, and polishing the UI. All generated code, experiments and results were reviewed, executed and verified; the notebooks were run end-to-end on Kaggle and the desktop application was tested against the exported artifacts.

---

## License

MIT License — see `LICENSE` for details.
