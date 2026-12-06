# AEROINTEL
### Aerospace Engine Health Intelligence & Predictive Maintenance Platform

AEROINTEL is a Flask-based aerospace engine health analytics platform designed to explore engine-condition data, inspect sensor behaviour, train machine-learning models, and support data-driven maintenance analysis.

It brings dataset intelligence, engine-condition classification, diagnostic predictions, interactive visualisation, simulation utilities, and report exports into one engineering dashboard.

> **Project status:** Research and development prototype. AEROINTEL is not an aircraft-certified system and must not be used to make flight-safety, airworthiness, or operational maintenance decisions.

---

## Overview

AEROINTEL provides a web-based engineering workspace for analysing structured engine sensor datasets. The backend uses Python, Flask, Pandas, NumPy, and scikit-learn. The frontend uses HTML, CSS, and JavaScript, with Chart.js and Three.js for visualisation.

### Dashboard modules

- **Platform Overview** — dataset, sensor-channel, fault-record, and model-status summaries.
- **Engine Monitoring** — engine-related monitoring views.
- **3D Engine Explorer** — interactive 3D engine visualisation.
- **Engine Intelligence** — dataset-driven analysis and intelligence views.
- **AI Diagnostics** — machine-learning-based engine-condition classification from supplied numerical features.
- **Engineering Analytics** — model evaluation and feature-importance information.
- **Maintenance** — maintenance workspace and history views.
- **Dataset Intelligence** — dataset preview, sensor statistics, class distribution, and data-quality summaries.
- **Simulation Lab** — simulation tools for development and exploration.
- **System Logs** — application event logs.
- **Reports and Exports** — dataset, model, and diagnostic report endpoints and downloadable outputs.

Feature availability depends on the required dataset and trained model being present and successfully loaded.

## Technology stack

| Layer | Technologies |
|---|---|
| Backend | Python, Flask |
| Data processing | Pandas, NumPy |
| Machine learning | scikit-learn, Random Forest, joblib |
| Frontend | HTML5, CSS3, JavaScript |
| Charts | Chart.js |
| 3D visualisation | Three.js |
| Data formats | CSV, JSON |

## Machine-learning workflows

### Engine-condition classification

The main Flask application includes a Random Forest Classifier workflow:

1. Loads the configured CSV dataset.
2. Detects a candidate target/label column from recognised names, or accepts a target column supplied to the training endpoint.
3. Selects numerical sensor features.
4. Handles missing numerical values using median imputation.
5. Encodes class labels.
6. Creates stratified training and test partitions.
7. Trains a Random Forest classifier.
8. Calculates accuracy, precision, recall, F1-score, confusion matrix, classification report, and feature importance.
9. Saves the fitted pipeline and metadata as a joblib model file.

### Remaining Useful Life (RUL) experiment

The separate script at ml/train_rul_fd001.py contains a Random Forest regression workflow for Remaining Useful Life estimation using NASA C-MAPSS FD001 data. It expects the FD001 files in a local directory configured in that script. Update that directory path before running it.

The RUL regression script is a separate workflow; it is not automatically used by the main Flask classifier.

## Repository structure

    AEROINTEL/
    ├── app.py
    ├── requirements.txt
    ├── .gitignore
    ├── ml/
    │   └── train_rul_fd001.py
    ├── static/
    │   ├── css/
    │   │   └── style.css
    │   ├── js/
    │   │   └── script.js
    │   └── images/
    │       └── engine-xf9/
    │           ├── xf9-full-left.jpg
    │           └── xf9-full-right.jpg
    └── templates/
        └── index.html

Runtime data and generated model files are stored in local data/ and models/ directories and are intentionally not included in this repository.

## Getting started

### 1. Clone the repository

    git clone https://github.com/Hirinzusarutob/AEROINTEL.git
    cd AEROINTEL

### 2. Create a virtual environment

**Windows PowerShell**

    py -m venv .venv
    .\.venv\Scripts\Activate.ps1

If PowerShell blocks script activation, you can use the virtual-environment Python executable directly:

    .\.venv\Scripts\python.exe -m pip install --upgrade pip

**macOS / Linux**

    python3 -m venv .venv
    source .venv/bin/activate

### 3. Install dependencies

    python -m pip install --upgrade pip
    pip install -r requirements.txt

### 4. Add the dataset

The main application expects this file:

    data/raw/gas_turbine_fault_detection.csv

Create the folders if necessary and place an appropriately licensed dataset at that path. The CSV should contain numerical feature columns and a labelled target column representing engine condition or fault class.

The application attempts to detect common target-column names. You can also specify the target column when calling the model-training endpoint.

The dataset is not bundled with this repository. Dataset analytics and model training require you to provide it locally.

### 5. Run the application

    python app.py

Open the local address printed by Flask. The default development address is usually:

    http://127.0.0.1:5000

Backend health endpoint:

    http://127.0.0.1:5000/api/health

### 6. Train the classification model

Once the dataset is available and the application is running, send a POST request to:

    /api/model/train

Example JSON request body:

    {
      "target_column": "fault"
    }

Replace fault with the actual target column name in your CSV. If the target column is omitted, the application attempts automatic detection.

Example using PowerShell:

    Invoke-RestMethod -Method Post -Uri "http://127.0.0.1:5000/api/model/train" -ContentType "application/json" -Body '{"target_column":"fault"}'

The trained model is saved locally at:

    models/aerointel_model.joblib

## API reference

The Flask backend exposes JSON endpoints for application health, dataset intelligence, model training, diagnostics, analytics, reports, and exports.

| Method | Endpoint | Purpose |
|---|---|---|
| GET | /api/health | Backend and data/model readiness |
| GET | /api/dataset/summary | Dataset summary |
| GET | /api/dataset/preview | Preview dataset records |
| GET | /api/dataset/sensors | Numerical sensor statistics |
| GET | /api/dataset/quality | Missing-value and data-quality summary |
| GET | /api/dataset/classes | Target class distribution |
| GET | /api/model/status | Model readiness and metadata |
| POST | /api/model/train | Train the classification model |
| GET | /api/analytics/feature-importance | Model feature importance |
| GET | /api/analytics/evaluation | Classification evaluation metrics |
| POST | /api/diagnostics/predict | Predict a class from supplied features |
| GET | /api/diagnostics/history | Recent in-memory diagnostic predictions |
| GET | /api/reports/dataset | Dataset report data |
| GET | /api/reports/model | Model report data |
| GET | /api/reports/diagnostics | Diagnostic report data |
| GET | /api/export/dataset | Download dataset as CSV |
| GET | /api/export/model | Download trained model artifact |
| GET | /api/export/diagnostics | Download diagnostic history as JSON |

For dataset preview, an optional limit query parameter controls the number of rows returned (maximum 100). For class distribution, an optional target_column query parameter selects the label column.

A diagnostic prediction request accepts a JSON object containing the trained model's required feature names. Values can be sent directly or inside a features property.

## NASA C-MAPSS FD001 RUL workflow

The separate training script is:

    ml/train_rul_fd001.py

It expects these files in the directory configured by DATA_DIR in the script:

- train_FD001.txt
- test_FD001.txt
- RUL_FD001.txt

Before running:

1. Obtain the dataset from an authorised source and review its usage terms.
2. Update DATA_DIR in the script to the directory containing the three files.
3. Install the project dependencies.
4. Run:

    python ml/train_rul_fd001.py

The script trains a Random Forest Regressor, performs an engine-wise validation split, evaluates on the supplied FD001 test set, and writes model and report artifacts under local models/ and reports/ directories. Generated artifacts are not committed to this repository.

## Data, model files, and reproducibility

The following are intentionally excluded from Git:

- Local datasets in data/
- Trained model artifacts in models/
- Generated reports in reports/
- Virtual environments and local environment files

This keeps the repository lightweight and avoids redistributing datasets or generated artifacts without confirming their licences and permissions.

For reproducible results, record the dataset source and version, target column, feature columns, train/test strategy, random seed, and evaluation metrics whenever you train a model.

## Limitations and responsible use

- A model prediction is a statistical output based on training data; it is not proof of an actual engine fault.
- Confidence scores are model probabilities and should not be interpreted as calibrated real-world failure probabilities unless calibration has been independently assessed.
- Dataset quality scores and statistical outlier checks are descriptive software indicators, not certified aircraft sensor limits.
- Performance on a held-out dataset does not establish performance on real aircraft, engines, operating environments, or unseen failure modes.
- This is a development and educational analytics prototype. It is not certified, validated, or approved for aircraft operation, maintenance release, or flight-safety decisions.
- Do not upload confidential, export-controlled, personal, or otherwise restricted data to a public repository.

## Contributing

Contributions, bug reports, and suggestions are welcome. For substantial changes, consider opening an issue first to discuss the proposed improvement. Keep changes focused and include steps to reproduce bugs or validate new features.

## License

See the LICENSE file in this repository for the applicable terms.

## Repository

https://github.com/Hirinzusarutob/AEROINTEL
