import numpy as np

def soil_moisture_ode(S, R, I, ET, k):
    """
    The continuous differential equation for soil moisture.
    dS/dt = Rainfall + Irrigation - Evapotranspiration - (Drainage_Coefficient * S)
    """
    return R + I - ET - (k * S)

def euler_method(S0, R_arr, I_arr, ET_arr, k, dt=1.0):
    """Simulates soil moisture using the first-order Euler method."""
    steps = len(R_arr)
    S = np.zeros(steps)
    S[0] = S0
    
    for t in range(steps - 1):
        dS = soil_moisture_ode(S[t], R_arr[t], I_arr[t], ET_arr[t], k)
        S[t+1] = S[t] + dS * dt
        S[t+1] = max(0, S[t+1]) # Moisture cannot be negative
    return S

def runge_kutta_4(S0, R_arr, I_arr, ET_arr, k, dt=1.0):
    """Simulates soil moisture using the more stable 4th-order Runge-Kutta (RK4) method."""
    steps = len(R_arr)
    S = np.zeros(steps)
    S[0] = S0
    
    for t in range(steps - 1):
        # We assume R, I, and ET are constant over the dt interval for this discrete dataset
        f1 = soil_moisture_ode(S[t], R_arr[t], I_arr[t], ET_arr[t], k)
        f2 = soil_moisture_ode(S[t] + 0.5 * dt * f1, R_arr[t], I_arr[t], ET_arr[t], k)
        f3 = soil_moisture_ode(S[t] + 0.5 * dt * f2, R_arr[t], I_arr[t], ET_arr[t], k)
        f4 = soil_moisture_ode(S[t] + dt * f3, R_arr[t], I_arr[t], ET_arr[t], k)
        
        S[t+1] = S[t] + (dt / 6.0) * (f1 + 2*f2 + 2*f3 + f4)
        S[t+1] = max(0, S[t+1])
    return S

def monte_carlo_rainfall(base_rainfall, num_simulations=1000, volatility=3.0):
    """
    Generates n scenarios of future rainfall by adding stochastic noise.
    Returns a 2D matrix of shape (num_simulations, days).
    """
    np.random.seed(42)
    days = len(base_rainfall)
    scenarios = np.zeros((num_simulations, days))
    
    for i in range(num_simulations):
        # Add random noise (normal distribution) scaled by volatility
        noise = np.random.normal(loc=0.0, scale=volatility, size=days)
        simulated_rain = base_rainfall + noise
        scenarios[i] = np.maximum(0, simulated_rain) # Rain can't be negative
        
    return scenarios