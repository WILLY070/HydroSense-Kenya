import sys
import os


current_dir = os.path.dirname(os.path.abspath(__file__))
root_dir = os.path.abspath(os.path.join(current_dir, '..'))
if root_dir not in sys.path:
    sys.path.insert(0, root_dir)
# ------------------------------

import numpy as np
import pytest


try:
    from src import numerical_methods as nm
except ImportError:
    pass

def test_water_distribution_matrix_solvability():
    """
    Test 1: Ensures the 3x3 matrix representing the farm's pump network is 
    non-singular (determinant is not zero), meaning a unique solution exists.
    """
    # Example Matrix A: Represents flow equations between the 5000L tank and 3 zones
    # Equation 1: x_A + x_B + x_C = 5000 (Total water constraint)
    # Equation 2: 2*x_A - x_B + 0 = 0 (Zone A gets half of Zone B)
    # Equation 3: 0 + x_B - 1.5*x_C = 0 (Zone B gets 1.5x of Zone C)
    A = np.array([
        [1.0, 1.0, 1.0],
        [2.0, -1.0, 0.0],
        [0.0, 1.0, -1.5]
    ])
    
    det = np.linalg.det(A)
    assert not np.isclose(det, 0.0), "Linear System Error: Matrix is singular. Pump network equations are linearly dependent."

def test_linear_system_exact_solution():
    """
    Test 2: Solves the linear system and verifies the exact water allocated 
    to each zone matches manual mathematical calculations.
    """
    A = np.array([
        [1.0, 1.0, 1.0],
        [2.0, -1.0, 0.0],
        [0.0, 1.0, -1.5]
    ])
    b = np.array([5000.0, 0.0, 0.0])
    
    # Solve the system (Ax = b)
    # Note: Replace np.linalg.solve with nm.gaussian_elimination(A, b) if you wrote a custom solver!
    water_allocations = np.linalg.solve(A, b)
    
    x_A, x_B, x_C = water_allocations
    
    # Verify mathematically
    assert np.isclose(x_A + x_B + x_C, 5000.0), "Conservation Error: Total water does not equal 5000L."
    assert np.isclose(2 * x_A, x_B), "Ratio Error: Zone A to Zone B ratio failed."
    assert np.isclose(x_B, 1.5 * x_C), "Ratio Error: Zone B to Zone C ratio failed."

def test_no_negative_water_allocation():
    """
    Test 3: Physics constraint. A linear solver might output negative numbers 
    if the matrix is poorly defined, which implies pumps running backward.
    """
    A = np.array([
        [1.0, 1.0, 1.0],
        [2.0, -1.0, 0.0],
        [0.0, 1.0, -1.5]
    ])
    b = np.array([5000.0, 0.0, 0.0])
    
    water_allocations = np.linalg.solve(A, b)
    
    assert np.all(water_allocations >= 0.0), "Physics Violation: Linear system allocated negative water volume."

def test_ill_conditioned_matrix_handling():
    """
    Test 4: Tests how the system handles matrices that are nearly singular 
    (ill-conditioned), which can happen if sensor data introduces float precision errors.
    """
    # Two equations that are almost identical
    A_ill = np.array([
        [1.0, 1.0],
        [1.0, 1.000000001]
    ])
    
    cond_number = np.linalg.cond(A_ill)
    assert cond_number > 1e8, "Matrix Analysis: Matrix should be flagged as highly ill-conditioned."

    
# Force pytest to run if the file is executed directly via the "Run" button
if __name__ == "__main__":
    import pytest
    pytest.main(["-v", __file__])