# InsightX

InsightX is a secure data analytics workspace built with Streamlit. Sign in, upload a CSV or Excel file, check data quality, ask questions in plain language, build charts, clean a working copy, try machine learning, and export reports. A built-in assistant answers questions about using InsightX.

## Features

- **Accounts:** sign up and log in; passwords are stored as salted scrypt hashes, accounts lock for 15 minutes after 5 failed attempts, and history is private to each user.
- **Dashboard, Datasets & Profile:** data quality, statistics, column profile, automated findings.
- **AI Analyst:** safe rule-based question engine (no API key, no generated code is executed).
- **Insights & Story:** business recommendations (for example which segment drove a drop and what to check), an automatic data story, and a "How this was calculated" panel on every insight showing columns, method and steps.
- **Auto EDA:** one-click exploratory analysis with a downloadable HTML report.
- **Compare Datasets:** differences in structure, averages, categories, trends and (with an ID column) added, removed and changed rows.
- **Visualizations:** 30 colorful chart types, including 8 real 3D charts (bar, scatter, bubble, line, surface, histogram, pie, donut) you can rotate and zoom. All chart code and colors live in `charts.py`.
- **Data Cleaning, ML Lab, Reports, History.**
- **Help assistant:** floating chat that only answers questions about InsightX.

## Run locally

```powershell
start.bat
```

Or manually: `pip install -r requirements.txt` then `streamlit run app.py`, and open http://localhost:8501.

## Go live

See [DEPLOYMENT_GUIDE.md](DEPLOYMENT_GUIDE.md).

## Tests

```powershell
pip install -r requirements-dev.txt
python -m pytest -q
```

## Project structure

```text
InsightX/
├── app.py                # UI and analytics
├── auth.py               # accounts, password hashing, per-user history
├── charts.py             # chart types and chart colors (edit here to add charts)
├── analytics.py          # insights, story, EDA, dataset comparison
├── assistant.py          # InsightX-only help assistant
├── requirements.txt
├── requirements-dev.txt
├── Dockerfile
├── start.bat / start.ps1
├── .streamlit/config.toml
├── tests/
└── data/                 # created at runtime (users database), git-ignored
```
