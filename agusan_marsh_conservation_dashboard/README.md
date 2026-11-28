# Agusan Marsh Conservation Dashboard

Modular Streamlit dashboard with sidebar upload above text-only navigation. The application blocks analytical outputs until a dataset is uploaded. It does not preload manuscript scores or simulated survey data.

## Run locally

```bash
pip install -r requirements.txt
streamlit run app.py
```

## Navigation
- Dashboard Overview
- Demographic and Conservation Assessment
- K-Means Behavioral Clustering
- Predictive Classification
- Statistical and Feature Analysis
- Conservation Analytics
- Reports and Recommendations

Upload CSV or Excel data from the sidebar. Outputs are computed from the uploaded dataset. Select variables explicitly for model analysis. This rebuilt modular package is a functional foundation, but should be reviewed against your manuscript's exact item/column mapping and validated with the actual dataset before research use.
