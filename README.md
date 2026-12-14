# HR-11: New-Hire 30-60-90 Day Onboarding & Early-Turnover Tracker

PGDM Human Resource Management Capstone Project — Onboarding & Retention Analytics Decision-Support Prototype.

## Local Setup & Run Instructions

1. Create a virtual environment (recommended):
   ```bash
   python -m venv .venv
   source .venv/bin/activate   # On Windows: .venv\Scripts\activate
   ```
2. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```
3. (Optional) Generate a standalone sample CSV:
   ```bash
   python generate_sample_csv.py --rows 150 --seed 42 --output sample_onboarding_data.csv
   ```
4. Launch the Streamlit application:
   ```bash
   streamlit run app.py
   ```

## Deploying to Streamlit Community Cloud

1. Push `app.py`, `requirements.txt`, `generate_sample_csv.py`, and `README.md` to a GitHub repository.
2. Sign in to [share.streamlit.io](https://share.streamlit.io).
3. Click **Create app** -> select your repository, branch, and set **Main file path** to `app.py`.
4. Click **Deploy** (no API keys or Secrets are required).

## Recommended GitHub Repository Structure

```text
hr11-onboarding-retention-tracker/
├── app.py
├── requirements.txt
├── generate_sample_csv.py
├── README.md
└── data/
    └── sample_onboarding_data.csv
```
