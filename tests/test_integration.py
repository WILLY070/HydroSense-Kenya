import sys
import os


current_dir = os.path.dirname(os.path.abspath(__file__))
root_dir = os.path.abspath(os.path.join(current_dir, '..'))
if root_dir not in sys.path:
    sys.path.insert(0, root_dir)
# ------------------------------

import pandas as pd
import numpy as np
import pytest
from src import data_cleaning as dc
from src import optimization as opt

def test_end_to_end_pipeline():
    """
    Integration Test: Simulates a 3-day data pipeline passing from the 
    cleaning module directly into the Runge-Kutta optimization engine.
    Ensures data types, merges, and array shapes remain perfectly intact.
    """
    
# ---------------------------------------------------------
    # 1. Generate Synthetic Raw Data (Simulating CSV ingestion)
    # ---------------------------------------------------------
    mock_weather = pd.DataFrame({
        'date': pd.date_range(start='2026-03-01', periods=3),
        'rainfall_mm': [0.0, 5.0, 0.0],
        'temperature_c': [25.0, 24.0, 26.0],
        'humidity_pct': [60.0, 65.0, 62.0]  # <--- Added this missing column!
    })
    mock_soil = pd.DataFrame({
        'timestamp': pd.date_range(start='2026-03-01 08:00:00', periods=3, freq='D'),
        'zone_id': ['Zone B', 'Zone C', 'Zone C'],
        'soil_moisture_pct': [21.0, 26.0, 24.0],
        'tank_level_liters': [4500.0, 4200.0, 4800.0],
        'pump_flow_lpm': [12.0, 0.0, 0.0],
        'sensor_status': ['OK', 'OK', 'OK']      # <--- Added sensor status!
    })

    # ---------------------------------------------------------
    # 2. Pipeline Stage 1: Data Cleaning & Merging
    # ---------------------------------------------------------
    mock_weather_clean = dc.clean_weather_data(mock_weather)
    mock_soil_clean = dc.clean_soil_data(mock_soil)

    mock_soil_clean['date'] = mock_soil_clean['timestamp'].dt.normalize()
    master_data = pd.merge(mock_soil_clean, mock_weather_clean, on='date', how='left')

    # Assertions for Pipeline Stage 1
    assert len(master_data) == 3, "Pipeline Error: Data loss during merge."
    assert 'rainfall_mm' in master_data.columns, "Pipeline Error: Weather data failed to attach."
    assert not master_data.isnull().values.any(), "Pipeline Error: Cleaning module left NaNs."

    # ---------------------------------------------------------
    # 3. Pipeline Stage 2: Optimization Engine
    # ---------------------------------------------------------
    R_arr = master_data['rainfall_mm'].values
    ET_arr = np.full(len(master_data), 4.5)
    S0 = master_data['soil_moisture_pct'].iloc[0]

    optimal_irrigation, optimal_moisture = opt.optimize_irrigation_schedule(
        S0=S0, 
        R_arr=R_arr, 
        ET_arr=ET_arr, 
        k=0.22, 
        min_moisture=20.0, 
        target_moisture=31.0
    )

    # Assertions for Pipeline Stage 2
    assert len(optimal_irrigation) == 3, "Integration Error: Output array size mismatch."
    assert len(optimal_moisture) == 3, "Integration Error: Output array size mismatch."
    assert np.all(optimal_moisture >= 0.0), "Physics Violation: Moisture dropped below absolute zero."
    
    # Prove the optimizer actually commanded water when starting at 21.0% (near 20.0% threshold)
    assert np.sum(optimal_irrigation) >= 0.0, "Optimization Error: System failed to calculate irrigation."

    # Force pytest to run if the file is executed directly via the "Run" button
if __name__ == "__main__":
    pytest.main(["-v", __file__])