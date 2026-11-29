# Changes in Reported Cyber Incidents Across U.S. Industries

Adrian Francisco Escobar - CSC 405

## Dataset

This project uses the University of Maryland Cyber Events Database:
<https://gotech.umd.edu/cyber-events-database>

The checked-in analysis uses the project snapshot `cyber_events_2026-10-30.csv`.

## Objective

The study asks how the representation of reported cyber incident records across
U.S. industries changed between 2014 and 2024. The unit of analysis is a
recorded organization-impact row; a row is not necessarily a distinct campaign.

## Tested setup

- Windows 11
- Python 3.13.15 in the project `.venv`
- Streamlit app in `src/app.py`
- Dependencies installed in `.venv` include pandas, NumPy, SciPy, scikit-learn,
  Altair, Streamlit, python-dotenv, and the Gemini/LangChain packages.

## Run

From the project root in PowerShell:

```powershell
.\.venv\Scripts\Activate.ps1
streamlit run src/app.py
```

Open the interactive analysis in the browser, or open
`http://localhost:8501/?view=report` for the printable Final report view.
