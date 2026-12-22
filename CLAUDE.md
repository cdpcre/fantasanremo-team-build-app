# Fantasanremo Team Builder - Claude Guidelines

## Current State (edition 2027)

The app runs on the 2027 edition. Read `docs/EDIZIONE_2027.md` first. In short:
- Data: `data/edizioni.json` (verified results 2021-2026), `data/roster_2027.json`, `data/anagrafica.json`
- Predictions: `backend/ml/modello.py`, a ridge regression on past results, group/duo and autumn
  momentum (Wikipedia views), back-tested by leaving one edition out. Traits tried and rejected:
  `docs/ANALISI_TRATTI.md`. The old FeatureBuilder/ensemble code was removed: `docs/ml/`,
  `docs/ML_FEATURES.md` and `docs/VALIDATION_STRATEGY.md` describe it and are kept only as history
- Edition year, rules, budget and prices come from the roster file: never hardcode them
- After a data change: `uv run python -m backend.ml.modello`, then `populate_db.py`, then
  `scripts/export_vercel_snapshot.py`

## Project Overview
Fantasanremo fantasy game team builder: verified results from past editions, score estimates for the
current one, squad validation and suggestion.

## Development Guidelines

### Python Environment
- This project uses **uv** as the package manager
- Always use `uv run` or `uv run python` to execute Python scripts
- Do NOT use `python` directly

### Command Examples
```bash
# Run Python scripts
uv run python scripts/update_fantasanremo_data.py

# Run backend server
cd backend && uv run uvicorn main:app --reload

# Install dependencies
cd backend && uv sync

# Run data pipeline
uv run python scripts/run_pipeline.py

# Refresh predictions
uv run python -m backend.ml.modello
```

### Git Workflow

#### Pre-commit Hook
A pre-commit hook automatically runs Ruff linter before each commit. The hook will:
- Check for linting issues with `ruff check`
- Verify code formatting with `ruff format --check`
- Block the commit if issues are found

#### Manual Linter Commands
```bash
# Check for issues
uv run ruff check backend/

# Auto-fix issues
uv run ruff check --fix backend/

# Format code
uv run ruff format backend/

# Check specific file
uv run ruff check backend/ml/modello.py
```

#### Ruff Configuration
- Line length: 100 characters
- Target Python: 3.10+
- Rules enabled: E, F, I, N, W, UP
- Ignores: E402 (sys.path imports), E741 (ML vars), N803/N806 (ML naming)

See `pyproject.toml` for full configuration.

## Working with Subagents

When working with subagents or AI assistants on this project, provide them with this context:

### Essential Background
1. **Project Type:** Full-stack Fantasy Sanremo team builder with ML predictions
2. **Tech Stack:**
   - Backend: Python, FastAPI, SQLite
   - Frontend: React + Vite, TypeScript, Tailwind CSS
   - ML: scikit-learn (ridge regression, 3 features)
   - Package Manager: uv (NOT pip or npm for Python)
3. **Data:** FantaSanremo results 2021-2026, predicting 2027

### Critical Guidelines for Subagents
- **Always use `uv run`** for Python commands (never `python` or `pip` directly)
- **Run linter before committing:** `uv run ruff check --fix backend/ && uv run ruff format backend/`
- **Validation:** leave one edition out, always compared with prices
- **Documentation:** Check `docs/` directory for domain knowledge

### Common Subagent Tasks
- **Feature Implementation:** Read `docs/EDIZIONE_2027.md`
- **Bug Fixes:** Check `docs/testing/` for test strategies
- **Frontend Work:** Review `docs/frontend/` for patterns and error handling
- **ML Work:** Read `backend/ml/modello.py` and `docs/EDIZIONE_2027.md`
- **Deployment:** Follow `docs/operations/DEPLOYMENT.md` and `DOCKER_COMMANDS.md`

## Specialized Documentation

### Core Documentation
- **`docs/PROJECT_STRUCTURE.md`** - Complete project structure and file descriptions
- **`docs/DATA_PIPELINE.md`** - Data ingestion, validation, and processing

### Frontend (docs/frontend/)
- **`docs/frontend/TESTING.md`** - Frontend testing strategies and patterns
- **`docs/frontend/ERROR_HANDLING_GUIDE.md`** - Error handling best practices

### Operations (docs/operations/)
- **`docs/operations/DEPLOYMENT.md`** - Deployment procedures and environments
- **`docs/operations/DOCKER_COMMANDS.md`** - Docker commands and container management

### Testing & Data
- **`docs/testing/BACKEND_TESTS.md`** - Backend testing documentation
- **`docs/data/FANTASANREMO_DATA.md`** - Fantasanremo data source documentation
