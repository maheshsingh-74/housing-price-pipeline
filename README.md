# House Prediction

This repository contains a housing price prediction project built with Python and Jupyter Notebook.

## Contents

- `dragon real estate.ipynb` - Main notebook with data exploration, model training, and prediction steps.
- `HousingData.csv` - Housing dataset used for model development.
- `housing.names` - Dataset metadata or attribute descriptions.
- `final_prediction.txt` - Output predictions from the model.

## Environment

The project uses a Python virtual environment (`.venv`) with the following key packages:

- `pandas`
- `numpy`
- `scikit-learn`
- `matplotlib`
- `seaborn`
- `jupyter`

## Setup

1. Activate the virtual environment:

```powershell
c:\Users\User\Desktop\house_prediction\.venv\Scripts\Activate.ps1
```

2. Install any required packages if needed:

```powershell
python -m pip install -r requirements.txt
```

> Note: A `requirements.txt` file is not included by default. If you need one, create it based on the packages used in the notebook.

## Usage

Open the notebook in Jupyter or JupyterLab:

```powershell
jupyter notebook "dragon real estate.ipynb"
```

or

```powershell
jupyter lab
```

Then run the notebook cells to explore the data and evaluate the model.

## Notes

- The dataset file `HousingData.csv` appears to be the core input for the notebook.
- `final_prediction.txt` likely contains final model predictions or results.
- Adjust the notebook paths if files are moved.
