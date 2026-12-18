# Earthquake Forecasting Using Machine Learning

A machine-learning-based project for retrospective, grid-based probabilistic earthquake forecasting using historical seismicity and geographical features. The project includes a research notebook, trained machine-learning models, data analysis outputs, and an interactive Streamlit application called **Seismic Watch**.

## 1. Project Overview

This project investigates whether historical earthquake activity can help estimate the probability of at least one earthquake of magnitude 4.0 or greater occurring within a geographical grid cell over the next 30 days.

The study uses an India-centred rectangular geographical region:

- Latitude: 5°–38° N
- Longitude: 67°–100° E
- Grid resolution: 2° × 2° (with clipped boundary cells)
- Historical observation window: 365 days
- Forecast horizon: 30 days

**Note:** The study region is a rectangular geographical area and does not exactly follow India's political boundaries. This project is an academic research prototype, not an operational earthquake early-warning system.

## 2. Project Structure

```text
Earthquake_Forecasting_Project/
│
├── archive/
│   ├── development_files/
│   └── references/
│
├── data/
│   ├── raw/
│   └── processed/
│
├── models/
│   ├── logistic_regression.joblib
│   └── random_forest.joblib
│
├── outputs/
│   ├── figures/
│   ├── reports/
│   └── results/
│
├── research_results/
│
├── Seismic_Watch_App/
│   ├── app.py
│   ├── requirements.txt
│   ├── README.md
│   ├── data/
│   └── models/
│
├── supplementary/
│   └── isc_catalogue_analysis/
│
├── Earthquake_Forecasting.ipynb
├── requirements.txt
├── README.md
└── .gitignore
```

## 3. Technologies Used

- Python
- Pandas and NumPy
- Scikit-learn
- Jupyter Notebook
- Matplotlib
- SHAP
- Streamlit
- Plotly
- USGS Earthquake API

## 3.1 Forecasting workflow

The research workflow converts the earthquake catalogue into time-ordered grid-cell observations, trains and evaluates the models, and then uses the saved Random Forest pipeline in the interactive application.

```mermaid
flowchart TD
    A[USGS historical earthquake catalogue] --> B[Data cleaning and validation]
    B --> C[Divide study region into 289 grid cells]
    C --> D[Generate rolling 365-day seismicity features]
    D --> E[Define next-30-day M4+ target]
    E --> F[Chronological train / validation / test split]
    F --> G[Train Logistic Regression and Random Forest]
    G --> H[Evaluate metrics and select threshold on validation data]
    H --> I[Save trained Random Forest pipeline]
    I --> J[Seismic Watch Streamlit application]
    J --> K[Generate grid-cell probability estimates]
    K --> L[Interactive map, ranked cells and CSV export]
```

## 4. Dataset

The project uses historical earthquake records obtained from the United States Geological Survey (USGS).

The dataset contains earthquake information including:

- Event time
- Latitude and longitude
- Magnitude
- Depth

The cleaned catalogue is used to construct geographical grid cells and generate historical seismicity features.

The ISC catalogue comparison is included as supplementary analysis and is not used as independent validation of the trained forecasting model.

## 5. Machine Learning Methodology

The forecasting workflow uses historical earthquake activity to construct features for each geographical grid cell.

### Features

The model uses ten input features:

1. Latitude centre
2. Longitude centre
3. Earthquake count in the previous 30 days
4. Earthquake count in the previous 90 days
5. Earthquake count in the previous 365 days
6. Mean magnitude in the previous 365 days
7. Maximum magnitude in the previous 365 days
8. Mean earthquake depth in the previous 365 days
9. Days since the last recorded earthquake
10. Forecast origin month

### Models

The following approaches are evaluated:

- Historical prevalence baseline
- Logistic Regression
- Random Forest

The models are evaluated using chronological data splitting and classification and probability-based performance metrics, including precision, recall, F1-score, ROC-AUC, PR-AUC, Brier score and log loss.

### Final test-set performance

The following results are from the notebook's chronological final test period (2021-09-01 to 2026-10-01). The first table uses the default classification threshold of 0.5.

| Model | Accuracy | Precision | Recall | F1-score | PR-AUC | ROC-AUC | Brier score |
|---|---:|---:|---:|---:|---:|---:|---:|
| Historical prevalence baseline | 0.9172 | 0.0000 | 0.0000 | 0.0000 | 0.0828 | 0.5000 | 0.0760 |
| Logistic Regression | 0.9297 | 0.8261 | 0.1920 | 0.3116 | 0.5056 | 0.8736 | 0.0562 |
| Random Forest | **0.9322** | 0.8225 | 0.2311 | 0.3609 | **0.5322** | **0.8888** | **0.0540** |

Because positive cases are relatively uncommon, accuracy alone is not sufficient to assess model performance. PR-AUC, recall, F1-score and probability calibration metrics are also important.

The Random Forest classification threshold was selected on the validation period by maximising F1-score. At its selected threshold of approximately **0.2471**, it achieved test precision of **0.5294**, recall of **0.4306** and F1-score of **0.4749**. Threshold selection was performed using validation data, not the final test data.

## 6. Installation Requirements

Install Python 3 and Git, then clone the repository:

```bash
git clone https://github.com/Anshol13/Earthquake_Forecasting_Project.git
cd Earthquake_Forecasting_Project
```

The research notebook and the Streamlit application use separate dependency files. Follow the relevant instructions below.

## 7. Running the Research Notebook

The research notebook reproduces the data processing, feature engineering, model training and evaluation workflow.

Open a terminal in the main project directory.

### Windows PowerShell

```powershell
py -3 -m venv .venv
.\.venv\Scripts\Activate.ps1

python -m pip install --upgrade pip
pip install -r requirements.txt

jupyter lab
```

Open `Earthquake_Forecasting.ipynb` in JupyterLab.

Select:

**Kernel → Restart Kernel and Run All Cells**

Make sure the notebook's working directory is the main project folder.

The notebook is designed to use the included datasets and does not automatically download a fresh earthquake catalogue.

## 8. Running the Seismic Watch Application

**Seismic Watch** is an interactive Streamlit application that uses the saved Random Forest model to generate probability estimates for the geographical grid cells.

It provides:

- Interactive earthquake probability map
- Forecast estimates for 289 geographical grid cells
- Historical earthquake activity features
- Highest-probability grid-cell summaries
- CSV export of forecast results
- Live USGS earthquake data retrieval
- Included historical catalogue mode for offline testing

### Step 1: Open the application directory

Open a separate terminal and navigate to the application folder:

```powershell
cd Seismic_Watch_App
```

### Step 2: Create a virtual environment

```powershell
py -3 -m venv .venv
.\.venv\Scripts\Activate.ps1
```

### Step 3: Install application dependencies

```powershell
python -m pip install --upgrade pip
pip install -r requirements.txt
```

### Step 4: Launch the application

```powershell
streamlit run app.py
```

Streamlit will start the local web server and provide a browser URL, usually:

```text
http://localhost:8501
```

Open the URL in your browser.

### Step 5: Generate a forecast

1. Select the earthquake data source.
2. Choose a forecast origin date.
3. Click **Generate forecast**.
4. Explore the estimated probabilities across the geographical grid.
5. Review the highest-probability cells.
6. Download the forecast results as a CSV file if required.

### Data Sources

The application provides two data options:

**Live USGS API**

Retrieves earthquake records for the 365-day historical observation window preceding the selected forecast origin. An internet connection is required.

**Included Historical Catalogue**

Uses the earthquake catalogue bundled with the application. This option supports offline testing, but forecast dates outside the catalogue's coverage may not produce valid historical estimates.

## 9. Model Files

The trained models are stored as Scikit-learn pipelines in Joblib format:

- `models/logistic_regression.joblib`
- `models/random_forest.joblib`

The Seismic Watch application uses the saved Random Forest pipeline.

The models require the same ten input features and feature ordering used during training.

## 10. Limitations

- The model estimates the probability of at least one M4.0+ earthquake occurring in a grid cell over a 30-day period.
- It does not predict the exact time, magnitude or epicentre of an earthquake.
- The model is trained retrospectively using historical earthquake catalogue data.
- Live USGS data retrieval does not automatically retrain the model.
- Prospective validation, probability calibration and monitoring for model drift are necessary before considering operational use.
- Classification accuracy should not be interpreted independently because positive earthquake-event cases are relatively uncommon.
- Model explanations describe predictive behaviour and do not establish physical causation.

**Seismic Watch is an academic research application and must not be used as an official earthquake warning or emergency decision-making system.**

## 11. Data Sources and References

- USGS Earthquake Catalogue: https://earthquake.usgs.gov/
- USGS Earthquake API: https://earthquake.usgs.gov/fdsnws/event/1/
- ISC Earthquake Catalogue: https://www.isc.ac.uk/

Refer to the research notebook and supplementary project documentation for additional methodology and analysis details.

## 12. Author

**Anshol Prasad**

MCA (Hons) – Data Science

Machine Learning | Data Science | Earthquake Forecasting

---

*This project was developed for academic and research purposes.*