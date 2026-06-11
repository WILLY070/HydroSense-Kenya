import sys
import os
import numpy as np
import pytest



current_dir = os.path.dirname(os.path.abspath(__file__))
root_dir = os.path.abspath(os.path.join(current_dir, '..'))
if root_dir not in sys.path:
    sys.path.insert(0, root_dir)
# ------------------------------

from src import simulation as sim

# ---------------------------------------------------------
# Differential Equation (ODE) Engine Tests
# ---------------------------------------------------------
def test_soil_moisture_ode_logic():
    """
    Test 1: Verifies the continuous ODE calculates the correct daily rate of change.
    Equation: dS/dt = R + I - ET - (k * S)
    """
    # Parameters: Moisture=25.0, Rain=5.0, Irrigation=10.0, ET=4.0, k=0.2
    # Math: dS/dt = 5.0 + 10.0 - 4.0 - (0.2 * 25.0) = 11.0 - 5.0 = 6.0
    rate = sim.soil_moisture_ode(S=25.0, R=5.0, I=10.0, ET=4.0, k=0.2)
    assert np.isclose(rate, 6.0), f"ODE Logic Error: Expected a rate of 6.0, got {rate}"

def test_euler_method_physics_bounds():
    """
    Test 2: Ensures the Euler simulation never drops below absolute zero moisture,
    even under extreme, unrealistic evapotranspiration.
    """
    S0 = 10.0
    R = np.array([0.0, 0.0, 0.0])
    I = np.array([0.0, 0.0, 0.0])
    ET = np.array([50.0, 50.0, 50.0]) # Massive evaporation
    k = 0.1
    
    S_sim = sim.euler_method(S0, R, I, ET, k)
    assert np.all(S_sim >= 0.0), "Physics Violation: Euler method allowed negative soil moisture."

def test_rk4_execution_and_shapes():
    """
    Test 3: Confirms the 4th-Order Runge-Kutta executes without precision failures
    and maintains expected output array shapes.
    """
    S0 = 20.0
    R = np.array([0.0, 5.0, 0.0, 10.0])
    I = np.array([0.0, 0.0, 0.0, 0.0])
    ET = np.array([4.0, 4.0, 4.0, 4.0])
    k = 0.15
    
    S_sim = sim.runge_kutta_4(S0, R, I, ET, k)
    
    assert len(S_sim) == len(R), "RK4 Error: Output array size does not match input time steps."
    assert not np.isnan(S_sim).any(), "RK4 Error: NaN (Not a Number) values generated during simulation."
    assert np.all(S_sim >= 0.0), "Physics Violation: RK4 allowed negative soil moisture."

# ---------------------------------------------------------
# Monte Carlo Stochastic Tests
# ---------------------------------------------------------
def test_monte_carlo_matrix_dimensions():
    """
    Test 4: Validates the stochastic scenario generator outputs the correct 2D matrix shape.
    """
    base_rain = np.array([0.0, 5.0, 0.0, 10.0, 0.0])
    num_sims = 150
    
    scenarios = sim.monte_carlo_rainfall(base_rain, num_simulations=num_sims, volatility=2.0)
    
    # We expect a matrix of 150 rows (scenarios) by 5 columns (days)
    assert scenarios.shape == (num_sims, len(base_rain)), "Monte Carlo Error: Output matrix shape mismatch."

def test_monte_carlo_no_negative_rainfall():
    """
    Test 5: Ensures simulated rainfall never drops below absolute zero, 
    even when the random normal distribution generates heavy negative noise.
    """
    base_rain = np.array([0.0, 0.0, 0.0])
    # Extremely high volatility forces the random generator to attempt negative values
    scenarios = sim.monte_carlo_rainfall(base_rain, num_simulations=500, volatility=10.0)
    
    assert np.all(scenarios >= 0.0), "Physics Violation: Monte Carlo generated negative rainfall."

    # Force pytest to run if the file is executed directly via the "Run" button
if __name__ == "__main__":
    pytest.main(["-v", __file__])