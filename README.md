# ✈️ Airline Passenger Satisfaction

## Project Overview
An interactive Data Preparation and Engineering application built using Python and Streamlit.

The project explores airline passenger satisfaction data, identifies data quality issues, applies feature engineering and preprocessing pipelines, and displays visualizations and execution logs.

**No machine learning model is trained.**

## Dataset
- Dataset: Airline Passenger Satisfaction
- Records: 103,904 passengers
- Source: Airline Passenger Satisfaction training dataset (`train.csv`)
- Features: Age, Gender, Customer Type, Travel Class, Flight Distance, Departure Delay, Arrival Delay, and Satisfaction.

The application supports uploading a raw CSV file.

## Data Preparation
- Exploratory Data Analysis (EDA)
- Missing value detection
- Duplicate detection
- IQR outlier detection
- Median imputation
- One-Hot Encoding
- StandardScaler
- Feature engineering: Total Delay

## Preprocessing Pipeline
Numerical features are processed using `SimpleImputer` and `StandardScaler`.

Categorical features are processed using missing-category handling and `OneHotEncoder`.

The application uses reusable Scikit-learn Pipelines and `ColumnTransformer`.

## Interactive Dashboard
The Streamlit application includes:

1. Explore & Visualize
2. Pipeline Builder
3. Results & Logging
4. About & Publish

## Logging
Python Logging records preprocessing steps, warnings, errors, and execution time.

## Project Files
- `app.py` — Streamlit interface
- `engine.py` — Reusable preprocessing functions
- `airline_features.csv` — Prepared dataset
- `requirements.txt` — Dependencies
- `README.md` — Documentation

## How to Run
Install dependencies:

```bash
pip install -r requirements.txt
```

Run the application:

```bash
python -m streamlit run app.py
```

## Live Application
https://ayaomr2001-airline-passenger-satisfaction-app-pud1b5.streamlit.app

## GitHub Repository
https://github.com/ayaomr2001/airline-passenger-satisfaction

## Technologies
Python, Pandas, NumPy, Scikit-learn, Plotly, Streamlit, Logging.

## Conclusion
This project demonstrates an interactive and reusable data preparation workflow for airline passenger satisfaction analysis, without training a machine learning model.
