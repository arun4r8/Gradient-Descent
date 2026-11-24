# Gradient Descent for Linear Models

Fits a line `ŷ = a·x + b` to two-column CSV data by batch gradient descent.

Rather than hand-coding the derivatives, the script defines the squared loss
`(a·x + b − y)²` symbolically in SymPy, differentiates it with respect to `a`
and `b`, and turns the derivatives into fast NumPy functions with `lambdify`.
Each iteration averages the gradient over every data point and steps `a` and `b`
downhill. `x` is standardized before descending and the fitted `a`, `b` are
converted back to the original units afterward.

## Usage

```bash
pip install pandas sympy numpy
python GradientDescent.py
# Enter CSV File Name: sample.csv
```

The CSV needs a header row. The first column is used as `x` and the second as `y`.
`sample.csv` holds three wingspan/height measurements.

## Parameters

Set at the top of the descent loop:

| Name | Value | Meaning |
|---|---|---|
| `learning_rate` | `0.1` | Step size |
| `tolerance` | `1e-6` | Stops early once both gradients are smaller than this |
| `max_iterations` | `10000` | Upper limit on steps |
