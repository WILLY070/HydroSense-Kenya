import numpy as np

# --- 1. Root Finding Methods ---
def bisection(f, a, b, tol=1e-5, max_iter=100):
    # Check if the initial bracket is valid
    if f(a) * f(b) >= 0:
        raise ValueError("Invalid bracket: f(a) and f(b) must have opposite signs.")
    
    for i in range(max_iter):
        c = (a + b) / 2.0
        if abs(f(c)) < tol or (b - a) / 2.0 < tol:
            return c, i + 1, "Converged"
        if f(c) * f(a) < 0:
            b = c
        else:
            a = c
    return (a + b) / 2.0, max_iter, "Max iterations reached"

def newton_raphson(f, df, x0, tol=1e-5, max_iter=100):
    x = x0
    for i in range(max_iter):
        fx = f(x)
        if abs(fx) < tol:
            return x, i + 1, "Converged"
        dfx = df(x)
        if dfx == 0:
            return x, i + 1, "Failed: Derivative is zero"
        x = x - fx / dfx
    return x, max_iter, "Max iterations reached"

def secant(f, x0, x1, tol=1e-5, max_iter=100):
    for i in range(max_iter):
        fx0 = f(x0)
        fx1 = f(x1)
        if abs(fx1) < tol:
            return x1, i + 1, "Converged"
        if fx1 - fx0 == 0:
            return x1, i + 1, "Failed: Division by zero"
        x_next = x1 - fx1 * (x1 - x0) / (fx1 - fx0)
        x0, x1 = x1, x_next
    return x1, max_iter, "Max iterations reached"

# --- 2. Numerical Differentiation ---
def forward_difference(y, dt):
    return (y[1:] - y[:-1]) / dt

def backward_difference(y, dt):
    return (y[1:] - y[:-1]) / dt

def central_difference(y, dt):
    return (y[2:] - y[:-2]) / (2 * dt)

# --- 3. Numerical Integration ---
def trapezoidal_rule(y, dx):
    n = len(y) - 1
    integral = y[0] + y[n]
    for i in range(1, n):
        integral += 2 * y[i]
    return (dx / 2.0) * integral

def simpson_rule(y, dx):
    n = len(y) - 1
    if n % 2 != 0:
        raise ValueError("Simpson's rule requires an even number of intervals (odd number of points).")
    integral = y[0] + y[n]
    for i in range(1, n):
        if i % 2 == 0:
            integral += 2 * y[i]
        else:
            integral += 4 * y[i]
    return (dx / 3.0) * integral

# --- 4. Linear Systems ---
def gaussian_elimination(A, b):
    """Solves Ax = b manually using Gaussian elimination with partial pivoting."""
    n = len(b)
    M = np.hstack([A, b.reshape(-1, 1)]).astype(float)
    
    # Forward elimination
    for i in range(n):
        # Partial pivoting
        max_row = np.argmax(abs(M[i:n, i])) + i
        M[[i, max_row]] = M[[max_row, i]] # Swap
        
        if M[i, i] == 0:
            raise ValueError("Matrix is singular!")
            
        for j in range(i+1, n):
            factor = M[j, i] / M[i, i]
            M[j, i:] -= factor * M[i, i:]
            
    # Back substitution
    x = np.zeros(n)
    for i in range(n-1, -1, -1):
        x[i] = (M[i, -1] - np.dot(M[i, i+1:n], x[i+1:n])) / M[i, i]
        
    return x