# AI Assistance and Transparency Log

**Project:** HydroSense-Kenya
**Course:** ICS 2207 Scientific Computing  
 

## Interaction Log

| Prompt Used | AI Output Summary | Accepted? | Modified? | Validation Method |
| :--- | :--- | :--- | :--- | :--- |
| "Can you explain to me how Euler and Runge Kutta methods work" | AI provided a conceptual explanation comparing Euler's linear steps to RK4's weighted average of slopes. | Yes | None | Checked against ICS 2207 lecture notes and observed divergence in the Level 5 simulation plots. |
| "Now explain monte carlo" | AI explained stochastic modeling and how adding random noise creates a probability distribution (cone of uncertainty). | Yes | None | Verified by adjusting volatility parameters in the code and observing the probability output. |
| "ModuleNotFoundError: No module named 'src' in Jupyter and pytest" | AI provided a `sys.path.append` workaround to force Python to recognize the root directory. | Partly | Updated to use `os.path.dirname(__file__)` for robust relative pathing in the test suite. | Ran the Jupyter cells and `pytest` in the terminal to confirm successful module imports. |
| "KeyError: 'humidity_pct' and 'tank_level_liters' during integration tests" | AI identified that the synthetic mock DataFrame was missing columns expected by `data_cleaning.py`. | Yes | Added all missing hardware columns (`pump_flow_lpm`, `sensor_status`) to the mock dataset. | Ran `test_integration.py` until a 100% pass rate was achieved. |
| "test_bisection_no_root_bracket FAILED: DID NOT RAISE ValueError" | AI provided an Intermediate Value Theorem check (`f(a) * f(b) >= 0`) to mathematically validate inputs before running the loop. | Yes | Integrated the constraint block directly into `src/numerical_methods.py`. | Reran the test suite to confirm the `ValueError` was successfully captured. |