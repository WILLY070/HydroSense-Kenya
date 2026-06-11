import sys
import os
import numpy as np
import pytest


current_dir = os.path.dirname(os.path.abspath(__file__))
root_dir = os.path.abspath(os.path.join(current_dir, '..'))
if root_dir not in sys.path:
    sys.path.insert(0, root_dir)
# ------------------------------

try:
    from src import numerical_methods as nm
except ImportError:
    pass

# ---------------------------------------------------------
# Bisection Method Tests
# ---------------------------------------------------------
def test_bisection_basic_root():
    """
    Test 1: Validates that the Bisection method correctly identifies a known root.
    Equation: f(x) = x^2 - 4. Root should be 2.0.
    """
    def f(x):
        return x**2 - 4.0
        
    root, iterations, status = nm.bisection(f, a=0, b=5, tol=1e-5)
    assert status == "Converged", "Bisection Error: Failed to converge on a simple root."
    assert np.isclose(root, 2.0, atol=1e-4), f"Bisection Error: Expected 2.0, got {root}"

def test_bisection_no_root_bracket():
    """
    Test 2: Ensures the Bisection method safely fails when given a bracket 
    that does not contain a root (i.e., f(a) and f(b) have the same sign).
    """
    def f(x):
        return x**2 + 1.0 # Parabola floating above the x-axis; never crosses zero
        
    with pytest.raises(ValueError) as excinfo:
        nm.bisection(f, a=0, b=5)
    assert "sign" in str(excinfo.value).lower() or "bracket" in str(excinfo.value).lower(), \
           "Bisection Error: Did not raise appropriate ValueError for invalid bracket."

# ---------------------------------------------------------
# Newton-Raphson Method Tests
# ---------------------------------------------------------
def test_newton_raphson_convergence():
    """
    Test 3: Validates the Newton-Raphson method's rapid convergence using derivatives.
    Equation: f(x) = x^3 - 27. Root should be 3.0.
    """
    def f(x):
        return x**3 - 27.0
    def df(x):
        return 3 * x**2
        
    root, iterations, status = nm.newton_raphson(f, df, x0=5.0, tol=1e-5)
    assert status == "Converged", "Newton-Raphson Error: Failed to converge."
    assert np.isclose(root, 3.0, atol=1e-4), f"Newton Error: Expected 3.0, got {root}"
    assert iterations < 15, "Newton-Raphson Error: Converged too slowly."

def test_newton_raphson_zero_derivative():
    """
    Test 4: Ensures Newton-Raphson handles a flat tangent (derivative = 0) 
    gracefully without throwing a fatal ZeroDivisionError crash.
    """
    def f(x):
        return x**2 - 1.0
    def df(x):
        return 2 * x
        
    # Starting exactly at x=0 means the derivative is 0
    root, iterations, status = nm.newton_raphson(f, df, x0=0.0, max_iter=50)
    assert "Failed" in status or root is None, "Newton Error: Did not fail gracefully on zero derivative."

# ---------------------------------------------------------
# Applied Physics / Agronomy Root Test
# ---------------------------------------------------------
def test_irrigation_drainage_root():
    """
    Test 5: Applies root finding to a physical HydroSense-Kenya constraint.
    Finds the exact irrigation volume (I) where the net moisture change is zero.
    Equation: f(I) = R + I - ET - k*S_target = 0
    """
    R = 0.0
    ET = 4.5
    k = 0.22
    S_target = 31.0
    
    def net_moisture_change(I):
        return R + I - ET - (k * S_target)
        
    # Bisection should find the exact irrigation amount to balance the equation
    optimal_I, _, status = nm.bisection(net_moisture_change, a=0, b=20)
    
    # Manual algebraic calculation: I = ET + (k * S_target) -> 4.5 + (0.22 * 31) = 11.32
    expected_I = ET + (k * S_target) 
    
    assert status == "Converged"
    assert np.isclose(optimal_I, expected_I, atol=1e-3), "Root Finding Error: Failed to solve physical irrigation equation."

# Force pytest to run if the file is executed directly via the "Run" button
if __name__ == "__main__":
    pytest.main(["-v", __file__])