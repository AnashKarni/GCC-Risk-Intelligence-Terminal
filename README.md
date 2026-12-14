# GCC Risk Intelligence & Prediction Hub

[![Open in Streamlit](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](https://gcc-risk-intelligence-terminal-hezmnnamvtwg55untjw2iw.streamlit.app/)

An end-to-end quantitative risk analytics and churn prediction dashboard built with Python, Streamlit, Machine Learning, SHAP explainability, automated PDF/Excel reporting, and Google Gemini AI.

---

## Live Demo
Access the deployed application here:  
**[GCC Risk Intelligence Terminal](https://gcc-risk-intelligence-terminal-hezmnnamvtwg55untjw2iw.streamlit.app/)**

---

## Key Features
- **Automated Risk & Outlier Diagnostics:** Scans banking and customer churn datasets to detect statistical anomalies, missing values, and risk concentrations.
- **Multi-Model ML Pipeline:** Trains and benchmarks **Logistic Regression**, **Random Forest**, and **XGBoost** with cross-validation, ROC-AUC curves, confusion matrices, accuracy, and F1-score comparisons.
- **SHAP Model Explainability:** Explains individual and global feature contributions behind model predictions for transparent risk auditing.
- **Gemini AI Data Assistant:** Interactive Q&A tab powered by Google Gemini API to query dataset insights and risk findings in natural language.
- **Executive Reporting:** One-click export of formatted **PDF** (`ReportLab`) and **Excel** (`XlsxWriter`) risk summary reports.

---

## Tech Stack
- **Frontend & Deployment:** Streamlit, Streamlit Community Cloud
- **Data & Visualization:** Pandas, NumPy, Matplotlib, Seaborn, OpenPyXL
- **Machine Learning & XAI:** Scikit-learn, XGBoost, SHAP
- **GenAI Integration:** Google Gemini API (`google-generativeai`), `python-dotenv`
- **Reporting:** ReportLab (PDF), XlsxWriter (Excel)

---

## Repository Structure
```text
GCC-Risk-Intelligence-Terminal/
├── app.py                  # Main Streamlit application & ML/AI pipeline
├── Churn_Modelling.csv     # Sample customer churn dataset
├── banking.csv.xlsx        # Sample banking risk dataset
├── requirements.txt        # Python dependencies
└── README.md               # Project documentation
```

---

## Run Locally
```bash
git clone [https://github.com/AnashKarni/GCC-Risk-Intelligence-Terminal.git](https://github.com/AnashKarni/GCC-Risk-Intelligence-Terminal.git)
cd GCC-Risk-Intelligence-Terminal
pip install -r requirements.txt
```

Launch the app:
```bash
streamlit run app.py
```
