# Agusan Marsh Conservation Analytics Dashboard

Streamlit dashboard aligned to the six research objectives. Upload an Excel or CSV survey file from the left sidebar.

## Run
```bash
pip install -r requirements.txt
streamlit run app.py
```

## Pages
Overview; Data Preparation; Demographic Profile; Knowledge & Attitudes; Behavioral Clusters (K-Means); Participation Prediction (Decision Tree, Naive Bayes, Random Forest); Correlations & Drivers (Spearman and Random Forest importance); Community Feedback & CCP planning.

The Q31 target is grouped into Likely to participate and Unlikely / uncertain. For prediction, Q26–30 are excluded by default to reduce target leakage. Review header detection and scoring conventions against the survey instrument before reporting results.
