PHISHING WEBSITE ANALYSIS   |   Local Streamlit dashboard

Stop Streamlit with Ctrl+C. Back up your previous app.py and .streamlit/config.toml.
Extract this ZIP directly into the ML PROJECT folder. Keep the .streamlit folder.
Use the same Python environment as your notebook. Run from the project directory
    py -3.12 -m streamlit run app.py

Keep your own trusted phishing_model.joblib from cell 19 next to app.py for scoring.
It is not distributed in this ZIP. No retraining is needed. If the file cannot be
loaded, dataset charts and the reported notebook scores remain available.

The included overview.csv.gz is a compressed, 11-column projection of 235,795 UCI
records. Leave it compressed. The sidebar also detects PhiUSIIL_Cleaned.csv beside
app.py if available. Both data files use original label 0 for phishing. Model
predictions use 1 for phishing, as defined in the notebook. The charts are
descriptive. Model results are fixed from the notebook except for the loaded
forest's feature importance. Update reported metrics if you change the model.

Demo: select com and org in Filters. Change URL length grouping. Hover over
Heatmap cells. Review the confusion matrix. In Score websites choose Manual
entry and edit Example B or upload profiles.csv. Choose a row for an explanation.
Only precomputed attributes are supported. No URLs are opened.

Source: Prasad & Chandra, PhiUSIIL Phishing URL (Website), UCI.
https://archive.ics.uci.edu/dataset/967/phiusiil+phishing+url+dataset
CC BY 4.0 https://creativecommons.org/licenses/by/4.0/
Adaptations: selected columns and two example records with identifiers removed.
