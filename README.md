# Gene Expression Matrix Analyzer (Streamlit)

## Run locally
```bash
python -m venv .venv
# Windows: .venv\Scripts\activate
source .venv/bin/activate

pip install -r requirements.txt
streamlit run app.py
```

## Input format
Columns:
- Col1: ID_REF
- Col2: Gene
- Col3..: Patient IDs

Rows:
- A row with ID_REF == Survival_time
- A row with ID_REF == Survival_event
- Two filter rows (any names)
- Remaining rows: probes/genes + expression values
