import numpy as np
import joblib

MARKET_METRICS_REGISTRY = {
    "Town Crime Rate (CRIM)": {"index": 0, "default": 3.61},
    "Zoned Large Lots Proportion (ZN)": {"index": 1, "default": 11.36},
    "Non-Retail Business Acres (INDUS)": {"index": 2, "default": 11.14},
    "Charles River Proximity (CHAS - 1:Near, 0:Far)": {"index": 3, "default": 0.07},
    "Nitric Oxides Level (NOX)": {"index": 4, "default": 0.55},
    "Average Rooms Per House (RM)": {"index": 5, "default": 6.28},
    "Pre-1940 Built Units Ratio (AGE)": {"index": 6, "default": 68.57},
    "Employment Center Distance (DIS)": {"index": 7, "default": 3.79},
    "Highway Accessibility Index (RAD)": {"index": 8, "default": 9.55},
    "Property Tax Rate per $10k (TAX)": {"index": 9, "default": 408.24},
    "Pupil-Teacher Ratio (PTRATIO)": {"index": 10, "default": 18.45},
    "Demographic Factor B": {"index": 11, "default": 356.67},
    "Lower Status Population % (LSTAT)": {"index": 12, "default": 12.65}
}

def execute_pipeline_prediction(user_inputs_dictionary):
    compiled_estimator = joblib.load("housing_predictor.pkl")
    engineered_input_matrix = np.zeros(13)
    
    for metric_name, config in MARKET_METRICS_REGISTRY.items():
        engineered_input_matrix[config["index"]] = config["default"]
        
    for metric_name, active_value in user_inputs_dictionary.items():
        target_index = MARKET_METRICS_REGISTRY[metric_name]["index"]
        engineered_input_matrix[target_index] = active_value
        
    # Standardize shape for prediction entry array
    prediction_raw = compiled_estimator.predict(engineered_input_matrix.reshape(1, -1))
    
    # Scale from dataset units ($1000s) to true value scale
    return float(prediction_raw[0] * 1000)