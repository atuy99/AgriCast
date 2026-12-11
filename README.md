# AgriCast Notebook

This notebook builds and evaluates a next-day farming-risk classifier for five Philippine provinces: Nueva Ecija, Isabela, Pangasinan, Iloilo, and Bukidnon.

## What it does

- Downloads hourly historical weather data from the Open-Meteo Historical Weather API for 2021-01-01 to 2025-12-31.
- Aggregates hourly observations to daily rainfall, maximum temperature, mean relative humidity, and maximum 10 m wind speed.
- Assigns daily rule-derived risk tiers and uses data through day `t` to predict the tier on day `t+1`.
- Creates province-specific lags of 1, 2, 3, and 7 days, plus 3-day and 7-day rainfall totals.
- Compares majority-class and rule-based persistence baselines with a class-weighted Decision Tree and Random Forest.
- Tunes tree models with five expanding, date-grouped cross-validation folds and evaluates the untouched 2025 test period.

## Risk-label rules

Rules are applied in this order:

| Tier | Condition |
|---|---|
| Flood/Drainage Alert | Rainfall >= 25 mm OR maximum wind >= 40 km/h |
| Heat Stress | Maximum temperature >= 36 C AND rainfall = 0 mm |
| Postpone Spraying | Rainfall >= 5 mm OR maximum wind >= 25 km/h |
| Safe/Normal | None of the above conditions apply |

## Requirements

Run the notebook in Google Colab or a Python environment with internet access. The setup cell installs:

```text
pandas
numpy
requests
scikit-learn
matplotlib
seaborn
joblib
```

## How to run

1. Run the setup and configuration cells.
2. Run the Open-Meteo download cell. It makes one archive request per province.
3. Review the missing-value, descriptive-statistics, and class-count outputs.
4. Run the feature-engineering cell. Lags are calculated within each province before all provinces are pooled.
5. Run the chronological split cell. Training uses 2021-2024; 2025 is reserved for final testing.
6. Run the date-grouped expanding cross-validation check. No date may appear in both training and validation within a fold.
7. Fit the baselines, Decision Tree, and Random Forest; then run the evaluation and sensitivity cells.
8. Save and share the generated CSV and other listed artifacts.

## Leakage controls

- The prediction target is `target_tier_next_day`, not the same-day risk tier.
- Model features use only weather available on day `t` or earlier.
- Lag and rolling features are computed separately per province.
- The first seven days per province and each province's final day are removed because they lack complete feature or target data.
- Hyperparameter tuning uses five expanding folds based on unique dates.
- The 2025 holdout is not used during tuning.

## Expected outputs

The notebook creates these files:

| File | Purpose |
|---|---|
| `agricast_lagged_dataset.csv` | Modeling dataset with weather, lags, current-day tier, and next-day target. |
| `agricast_test_metrics.csv` | Accuracy, macro-F1, and macro recall for every model. |
| `agricast_depth_sensitivity.csv` | Decision Tree depth-sensitivity results. |
| `agricast_best_decision_tree.joblib` | Fitted best Decision Tree pipeline. |
| `agricast_best_random_forest.joblib` | Fitted best Random Forest pipeline. |

## Data source and attribution

Data are requested from:

```text
https://archive-api.open-meteo.com/v1/archive
```

The request uses `temperature_2m`, `relative_humidity_2m`, `precipitation`, and `wind_speed_10m` in the `Asia/Manila` timezone. Open-Meteo historical weather data are reanalysis-derived and should not be treated as field-station measurements or verified crop outcomes.

Open-Meteo's free API is for non-commercial use and provides data under CC BY 4.0. Cite it as:

> Zippenfenig, P. (2023). *Open-Meteo.com Weather API* [Computer software]. Zenodo. https://doi.org/10.5281/zenodo.7970649

## Interpretation note

The labels represent fixed weather-advisory rules, not observed crop damage or farmer decisions. A high score therefore measures agreement with those threshold-derived labels. In particular, compare macro-F1 with high-risk recall: persistence may be a strong baseline under autocorrelated weather, while a learned model may be useful when finding more Heat Stress or Flood/Drainage Alert days is worth extra false alarms.
