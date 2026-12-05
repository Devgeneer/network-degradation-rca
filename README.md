# network-degradation-rca
ML Engineer — Predictive Network Degradation &amp; Root Cause

## CI

GitHub Actions runs on pushes to `main`, pull requests, and manual dispatches using Python 3.13
(matching the notebooks). It installs the project dependencies and CI tools from
`requirements-ci.txt`, checks Python and notebook code with Ruff, validates notebook
schemas, and executes the ingestion and EDA notebooks on 12 small synthetic Excel
files in a temporary directory.

The smoke test checks the Excel-to-Parquet round trip, including timestamps, user IDs,
missing coordinates, zero-duration sessions, and source filenames. It does not download
the real dataset, modify saved notebooks, or validate model quality on production data.
Ruff currently checks syntax and high-confidence errors; exploratory unused imports
and notebook formatting are not blocked.

Run the same checks locally from the repository root:

```bash
python3.13 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-ci.txt
ruff check .
python -m pytest -q
```
