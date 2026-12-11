# Superconductor critical temperature: random vs grouped cross-validation

ESE 4020 final project, group FCC. We predict a superconductor's critical temperature (Tc, in kelvin) from 81 inputs computed from its chemical formula. The same material, and close relatives of it, appear in the data many times, so we ask how much random cross-validation flatters each model. We compare the mean, least squares, ridge, PCR, kNN and gradient boosting under three kinds of 5-fold CV (random folds, folds grouped by material, and folds grouped by the set of elements in the formula), then score a sealed test set of materials.

Data: [UCI Superconductivity Data](https://archive.ics.uci.edu/dataset/464/superconductivty+data) (Hamidieh, 2018), CC BY 4.0. `analysis.py` downloads it on the first run.

## Run

```
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
.venv/bin/python analysis.py
.venv/bin/python analysis.py --test
.venv/bin/python plot.py
```

`analysis.py` runs the cross-validation and the checks against the paper. Most of its time goes to boosting. `analysis.py --test` refits each model on the development set at the setting CV chose, read from `results/summary.csv`, and scores the sealed test set. The seed (4020) and every tuning grid are at the top of `analysis.py`.

## Results

| File | Contents |
|---|---|
| `results/cv_rmse.png` | CV RMSE per model under the three schemes, and the cost of grouping |
| `results/test_rmse.png` | Test RMSE on seen and unseen element sets, next to the CV estimates |
| `results/tuning.png` | CV RMSE over each tuning grid, with the setting CV chose under each scheme |
| `results/summary.csv` | RMSE, chosen setting and 95% intervals for each model and scheme |
| `results/paired.csv` | Paired differences between models and between schemes |
| `results/tuning.csv` | CV error for every setting on every grid |
| `results/test.csv` | Test RMSE on all rows, and split by seen and unseen element sets |
| `results/test_paired.csv` | Paired differences between models on the test set |
| `results/test_facts.json` | Test set counts, and how close its unseen element sets are to the development set |
| `results/facts.json` | Data counts, the checks against the paper, and the repeated-material floor |
