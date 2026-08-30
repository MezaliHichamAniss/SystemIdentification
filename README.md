# SystemIdentification

Minimal Python implementation of an **AI-style agent** for identifying a linear
discrete-time system (SISO), intended as a practical base for later controller
design on real systems.

## What is implemented

- Identification model: `y[k] = a*y[k-1] + b*u[k-1]`
- Least-squares parameter estimation for `a` and `b`
- Validation metrics (`rmse`, `fit_percent`)
- Basic safety checks on data quality before estimation

## Run

```bash
python /home/runner/work/SystemIdentification/SystemIdentification/system_identification_agent.py
```

## Test

```bash
python -m unittest discover -s /home/runner/work/SystemIdentification/SystemIdentification/tests -p "test_*.py"
```