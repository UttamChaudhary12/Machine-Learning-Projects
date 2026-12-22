# Bike-sharing demand analysis

[Ride_Sharing.ipynb](Ride_Sharing.ipynb) estimates total daily bicycle rentals (`cnt`) from calendar features and observed weather. The shared [day.csv](../data/day.csv) contains 731 daily observations from January 2011 through December 2012. [UCI Bike Sharing Dataset](https://archive.ics.uci.edu/dataset/275/bike+sharing+dataset)

## Run the notebook

From the repository root, install the dependencies in your Python environment and launch Jupyter.

```bash
python -m pip install jupyterlab numpy pandas matplotlib seaborn scikit-learn xgboost
python -m jupyterlab BikeSharing/Ride_Sharing.ipynb
```

The notebook reads `data/day.csv` relative to the kernel's working directory. If the kernel starts inside `BikeSharing`, run `%cd ..` in a new first cell before running the notebook from top to bottom.

## Method and results

The notebook checks date coverage and rental totals, then reserves the last 147 days as a holdout. It compares 11 regressors with a training-mean baseline using five expanding-window validation folds on the first 584 days. It tunes the two strongest candidates by validation RMSE. The predictors exclude `casual` and `registered` because their sum gives the target.

| Model | Holdout MAE (rentals) | Holdout RMSE (rentals) | R² |
| --- | ---: | ---: | ---: |
| Tuned Elastic Net | 1,036 | 1,373 | 0.464 |
| Training-mean baseline | 2,290 | 2,561 | -0.866 |

The saved run reduced holdout RMSE by 46.4%. The notebook plots prediction errors over time and summarizes them by month. The results cover one holdout period and use observed weather. An advance forecast would need weather forecasts available when the predictions are made.
