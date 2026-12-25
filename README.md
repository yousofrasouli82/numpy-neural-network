# When 98% accuracy hides failure

Can a neural network learn a rare class from three coordinates?

The NumPy network has three hidden layers of ten sigmoid units, full-batch backpropagation and half-squared loss.

## Main finding

The network matched the always-positive baseline at 98.45% accuracy and missed all 31 negatives. A weighted logistic control recovered all 31, with 92.95% overall accuracy. Balanced accuracy rose from 50% to 96.42%.

## Run locally

Use Python 3.12 from the repository root. These commands use PowerShell.

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m unittest -v
.\.venv\Scripts\python.exe main.py
```

On Linux or macOS, use `.venv/bin/python` as the interpreter after creating the environment. Use the environment interpreter for all additional commands.

The script prints the training loss every ten epochs, then both classifiers’ results. Data come from the self-contained coursework variant and require no JSON files.

## Interpretation

The added control uses centered squares informed by the generator and inverse class weights. Its advantage combines both changes. It does not isolate the effect of weighting.

[Read the technical report](docs/report.md) · [Inspect the implementation](main.py) · [Review the test](test_main.py)
