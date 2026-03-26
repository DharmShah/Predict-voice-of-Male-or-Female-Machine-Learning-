# Voice Classification Project

![Python](https://img.shields.io/badge/Python-3.x-blue?logo=python)
![Streamlit](https://img.shields.io/badge/Streamlit-App-red?logo=streamlit)
![Model](https://img.shields.io/badge/Model-Joblib-success)
![ML](https://img.shields.io/badge/Type-Machine%20Learning-brightgreen)

A machine learning project that predicts whether a voice is **Male** or **Female** using acoustic voice features.

## What I Used

### Tools and Technologies
- Python
- Jupyter Notebook (`project1.ipynb`) for experimentation/training workflow
- Streamlit (`streamlit_app.py`) for interactive web app UI
- Joblib (`voice_model.joblib`) for model serialization

### Python Libraries
- `pandas` for data handling
- `streamlit` for app interface
- `joblib` for loading saved model bundle
- `os` and `copy` for file path and preset handling
- `scikit-learn` (used by saved model pipeline for prediction/encoding)

### Project Files
- `voice.csv` - dataset used for training/testing
- `voice_model.joblib` - trained model bundle (`model`, `label_encoder`, `feature_columns`, `feature_defaults`)
- `streamlit_app.py` - main prediction app
- `project1.ipynb` - notebook workflow

## Dataset Overview

- Total rows: **3168**
- Total columns: **21**
- Target column: **label**
- Classes: **male**, **female**

### Feature Columns
`meanfreq, sd, median, Q25, Q75, IQR, skew, kurt, sp.ent, sfm, mode, centroid, meanfun, minfun, maxfun, meandom, mindom, maxdom, dfrange, modindx, label`

## Visualizations

### 1) Class Distribution

```mermaid
pie title Voice Dataset Class Distribution
    "Male" : 1584
    "Female" : 1584
```

### 2) End-to-End App Flow

```mermaid
flowchart LR
    A[User Input Voice Features] --> B[Streamlit App]
    B --> C[Load voice_model.joblib]
    C --> D[Model Prediction]
    D --> E[Label Encoder Decode]
    E --> F[Output: Male/Female + Confidence]
```

### 3) Feature Grouping (Conceptual)

```mermaid
graph TD
    A[Voice Features] --> B[Frequency Features]
    A --> C[Statistical Features]
    A --> D[Spectral Features]

    B --> B1[meanfun]
    B --> B2[minfun]
    B --> B3[maxfun]
    B --> B4[centroid]

    C --> C1[median]
    C --> C2[Q25]
    C --> C3[Q75]
    C --> C4[IQR]
    C --> C5[skew]
    C --> C6[kurt]

    D --> D1[sp.ent]
    D --> D2[sfm]
    D --> D3[mode]
```

## Streamlit App Features

- Quick test presets:
  - Female sample
  - Male sample
  - Custom input mode
- Numeric input validation for custom entries
- Class prediction with confidence score
- Probability bar chart for each class
- Reset functionality

## How to Run Locally

1. Clone this repository.
2. Install dependencies:

```bash
pip install streamlit pandas scikit-learn joblib
```

3. Run the Streamlit app:

```bash
streamlit run streamlit_app.py
```

## Suggested GitHub Sections You Can Add Later

- Model performance metrics (Accuracy, Precision, Recall, F1)
- Confusion matrix image from notebook
- ROC/AUC plot (if probabilities are evaluated on test data)
- Demo GIF of Streamlit app usage

## Repository Structure

```text
.
|- project1.ipynb
|- streamlit_app.py
|- voice_model.joblib
|- voice.csv
|- README.md
```

## Future Improvements

- Add model training script (`train.py`) for reproducibility
- Track experiments with model versions
- Add input sliders with realistic feature ranges
- Deploy on Streamlit Community Cloud

---
If you want, I can also generate a polished `requirements.txt` and a cleaner project structure (`src/`, `data/`, `models/`) next.
