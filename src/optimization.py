import numpy as np
from src.simulation import runge_kutta_4

def optimize_irrigation_schedule(S0, R_arr, ET_arr, k, min_moisture, target_moisture):
    """
    Optimizes the irrigation schedule to minimize total water use.
    Logic: Only irrigate when soil moisture is projected to drop below the minimum threshold.
    When it does, calculate the exact amount of water needed to reach the target moisture.
    """
    days = len(R_arr)
    I_optimized = np.zeros(days)
    S_simulated = np.zeros(days)
    S_simulated[0] = S0
    
    for t in range(days - 1):
        # Predict tomorrow's moisture with ZERO irrigation today using Euler approximation
        predicted_S = S_simulated[t] + R_arr[t] + 0.0 - ET_arr[t] - (k * S_simulated[t])
        
        if predicted_S < min_moisture:
            # Calculate exactly how much water is needed to reach target_moisture
            required_irrigation = target_moisture - predicted_S
            I_optimized[t] = required_irrigation
        
        # Now step forward with the actual decision applied
        # We use a 1-day RK4 step to update the state.
        # RK4 requires arrays for R, I, and ET, so we pass small 2-element arrays for the current step.
        S_simulated[t+1] = runge_kutta_4(S_simulated[t], 
                                         [R_arr[t], R_arr[t+1]], 
                                         [I_optimized[t], 0], 
                                         [ET_arr[t], ET_arr[t+1]], 
                                         k)[1]
                                         
    return I_optimized, S_simulated