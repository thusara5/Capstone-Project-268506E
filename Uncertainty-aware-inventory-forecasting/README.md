# Inventory Intelligence — Capstone 268506E

Uncertainty-aware machine learning-based demand forecasting and inventory replenishment optimization. Research prototype, not a live ordering system.

## Setup

Use the Python version of the original training environment (check `python --version` there). From this directory create a virtual environment, activate it and run:

```bash
python -m pip install -r requirements.txt
python -m streamlit run app.py
```

The dependency pins are retained from the original environment for direct dependencies; availability on a clean cloud environment must be verified. Saved models require scikit-learn 1.10.0. Only load trusted joblib files.

## Dataset

[Retail Store Inventory and Demand Forecasting (Kaggle)](https://www.kaggle.com/datasets/atomicd/retail-store-inventory-and-demand-forecasting). 76,000 rows, 5 stores, 20 products. Input: `data/raw/sales_data.csv`. Check dataset redistribution terms before publishing.

## Architecture

![Final architecture](assets/system_architecture_final.png)

## Reproduce final experiments

Run from project directory. Training overwrites saved models and results; back up first.

```bash
python src/10_final_model_training.py
python src/11_uncertainty_evaluation.py
python src/12_advanced_inventory_optimization.py
python src/13_scenario_analysis.py
```

Earlier scripts 01–09 document preliminary experiments; do not mix their results with the final daily simulation.

## Final results

| Metric | Result |
|---|---:|
| Seasonal naive WAPE | 21.41% |
| Random forest WAPE | 20.30% |
| Quantile P50 WAPE | 17.70% |
| Original / calibrated coverage | 65.95% / 72.99% |
| Traditional / P50 / uncertainty-aware fill | 84.93% / 88.68% / 96.74% |
| Stockout item-day reduction vs traditional | 79.77% |
| Lowest default illustrative cost | 3,031,482 (buffer 0.50) |
| Lowest tested cost at 95% minimum fill | 3,047,780 (buffer 0.75) |

## Dashboard

Overview, historical and saved-model forecasting, uncertainty analysis, inventory order calculator, retrospective scenario comparison, model evaluation and methodology. CSV exports are available.

## Tests

```bash
python -m pip install -r requirements-dev.txt
python -m pytest -q
```

## Limitations

Coverage remains below 80%; overlapping forecast windows and temporal shifts limit coverage guarantees. Daily review assumes six intervening days and arrival before demand on day t+7. Costs are illustrative weights, lost sales are assumed, and capacity and minimum order constraints are omitted. Policy selection is retrospective, not independently validated. Higher availability requires more inventory. No live API or purchase order integration.

## Deployment

Use `app.py` as the Streamlit entry point (include the project subdirectory if the repository contains it). Keep data, models, results and assets available. Exclude virtual environments, caches and secrets. Verify the exact Python and dependency versions in a clean environment before deploying.
