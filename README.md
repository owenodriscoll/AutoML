[![PyPI version](https://img.shields.io/pypi/v/py-automl-lib.svg?color=4c1)](https://pypi.org/project/py-automl-lib/)

# automl: Automated Machine Learning

automl finds, tunes and combines machine-learning models for tabular regression and classification. It uses scikit-learn, LightGBM, XGBoost, CatBoost and Optuna.

1. **Optimize**: Optuna tunes the hyperparameters, the scaling of `X` and (for regression) the transformation of `y`. Weak trials stop early.
2. **Select**: automl takes the best trial of each model.
3. **Stack**: automl combines the selected models into one final model and evaluates it on test data.

## Installation
Create and activate a new environment with Python 3.11 or 3.12:
```
conda create -n ENVNAME -c conda-forge python=3.11
conda activate ENVNAME
```

Install the package:
```
python3 -m pip install py-automl-lib
```

Optionally, include `shap` for feature-importance analyses:
```
python3 -m pip install "py-automl-lib[shap]"
```

## Use

### Minimal
```python
import pandas as pd
from sklearn.datasets import make_regression
from automl import AutomatedRegression

X, y = make_regression(n_samples=1000, n_features=5, noise=10, random_state=42)
X = pd.DataFrame(X, columns=['a', 'b', 'c', 'd', 'e'])

regression = AutomatedRegression(
    y=y,
    X=X,
    n_trial=10,
    models_to_optimize=['bayesianridge', 'lightgbm'],
    write_folder='results/minimal',
    )

regression.apply()
regression.summary  # {model: [[mean, std] per metric]}, for each model and for 'stacked'
regression.y_pred   # predictions of the stacked model for regression.X_test
```

Use a new `write_folder` for each experiment. If the folder contains earlier trials, automl skips the optimization and uses those trials.

The next examples use the same `X` and `y`. The [example notebook](https://github.com/owenodriscoll/AutoML/blob/main/examples/example_notebook.ipynb) shows more cases.

### Expanded options
Only `y` and `X` are necessary. This example shows the other options, except those for [groups](#grouped-data).

```python
from optuna.pruners import HyperbandPruner
from optuna.samplers import TPESampler
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.model_selection import KFold

# -- add categorical features
inf = float('inf')
X_cat = X.assign(
    colour=pd.cut(X['a'], bins=[-inf, -0.5, 0.5, inf], labels=['red', 'green', 'blue']),
    size=pd.cut(X['b'], bins=[-inf, 0, inf], labels=['1_small', '2_large']),
    )

regression = AutomatedRegression(
    y=y,
    X=X_cat,

    # -- models
    models_to_optimize=['bayesianridge', 'lassolars', 'lightgbm'],
    models_to_assess=['bayesianridge', 'lightgbm'],  # models to stack (default: models_to_optimize)
    n_weak_models=2,                                 # extra random trials to stack, per model
    stacking_meta_learner='loss',                    # 'loss': weights that optimize the metric, or 'ridge'

    # -- metrics
    metric_optimise=r2_score,                        # function or CustomLoss, not a lambda
    optimisation_direction='maximize',               # or 'minimize'
    metric_assess=[mean_absolute_error, r2_score],   # extra metrics in the summary

    # -- features
    nominal_columns=['colour'],                      # one-hot encoding
    ordinal_columns=['size'],                        # integer encoding, in alphabetical order
    spline_value={'n_knots': 5, 'degree': 3},        # trials with and without spline and polynomial features
    poly_value={'degree': 2, 'interaction_only': True},
    pca_value={'n_components': 0.95},                # always applied if set

    # -- target transformation (default: optimized), {'skip': True} disables it
    transformer_kwargs={'n_quantiles': 200, 'output_distribution': 'normal'},

    # -- optimization
    n_trial=50,                                      # per model
    timeout_study=600,                               # seconds per model
    timeout_trial=120,                               # seconds, not for catboost, n_jobs > 1 or Windows
    n_jobs=1,                                        # parallel trials
    sampler=TPESampler(seed=42),
    pruner=HyperbandPruner(min_resource=1, max_resource='auto', reduction_factor=3),
    boosted_early_stopping_rounds=100,               # lightgbm, xgboost and catboost

    # -- validation
    test_frac=0.2,                                   # test data, not used for optimization
    cross_validation=KFold(n_splits=5, shuffle=True, random_state=42),
    fit_frac=[0.2, 0.4, 0.6, 1],                     # data fractions after which weak trials can stop

    # -- storage
    write_folder='results/expanded',
    reload_study=False,                              # True: add trials to an earlier run
    reload_trial_cap=False,                          # True: n_trial includes the earlier trials
    overwrite_stacked_model=False,                   # True: replace the saved stacked model

    # -- other
    random_state=42,
    warning_verbosity='ignore',                      # or for example 'always'
    show_progress_bar=False,
    )

regression.apply()
```

### Models

| Task | Names |
|---|---|
| Both | `dummy`, `lightgbm`, `xgboost`, `catboost`, `adaboost`, `gradientboost`, `histgradientboost`, `knn`, `sgd`, `bagging` |
| Regression only | `bayesianridge`, `lassolars`, `elasticnet`, `svr` |
| Classification only | `svc` |

### Classification
`AutomatedClassification` has the same options. Set `needs_proba=True` for metrics that need class probabilities.
```python
from sklearn.metrics import log_loss
from automl import AutomatedClassification, CustomLoss

classification = AutomatedClassification(
    y=(y > 0).astype(int),
    X=X,
    metric_optimise=CustomLoss(log_loss, needs_proba=True),
    optimisation_direction='minimize',
    n_trial=10,
    models_to_optimize=['lightgbm', 'histgradientboost'],
    write_folder='results/classification',
    )

classification.apply()
```

### Custom loss
automl uses `metric_optimise` for optimization, early stopping, stacking and evaluation. To also train LightGBM, XGBoost and CatBoost regressors on it, supply the gradient and hessian of the summed loss.
```python
import numpy as np
from automl import CustomLoss

def weights(error):
    return np.where(error < 0, 3, 1)  # predictions that are too low cost three times more

def asymmetric_error(y_true, y_pred):
    error = np.ravel(y_pred) - np.ravel(y_true)  # ravel, because the shapes can differ
    return np.mean(weights(error) * error ** 2)

def asymmetric_grad_hess(y_true, y_pred):
    error = y_pred - y_true
    return 2 * weights(error) * error, 2 * weights(error)

regression = AutomatedRegression(
    y=y,
    X=X,
    metric_optimise=CustomLoss(asymmetric_error, grad_hess=asymmetric_grad_hess),
    optimisation_direction='minimize',
    n_trial=10,
    models_to_optimize=['lightgbm', 'xgboost'],
    write_folder='results/custom_loss',
    )

regression.apply()
```
A `LossFallbackWarning` tells you when a model cannot train on the loss. See `help(CustomLoss)` for the limits, and the [custom loss notebook](https://github.com/owenodriscoll/AutoML/blob/main/examples/custom_loss_demo.ipynb) for more examples.

### Multiple targets
Supply a `y` with two or more columns. The metric then receives all targets at once and must return one number.
```python
regression = AutomatedRegression(
    y=pd.DataFrame({'first': y, 'second': y + 10 * X['a']}),
    X=X,
    n_trial=10,
    models_to_optimize=['bayesianridge', 'xgboost'],
    write_folder='results/multiple_targets',
    )

regression.apply()
```

### Grouped data
Use this if the target is only valid for groups of rows. automl aggregates the targets and predictions per group before it calculates the loss. It also keeps each group together in all data splits.
```python
index = pd.MultiIndex.from_product([range(100), range(10)], names=['site', 'sample'])

regression = AutomatedRegression(
    y=pd.Series(y, index=index),
    X=X.set_index(index),
    group_by_index_columns=['site'],
    agg_func='mean',  # 'mean' and 'sum' also apply to the training of lightgbm and xgboost
    n_trial=10,
    models_to_optimize=['bayesianridge', 'lightgbm'],
    write_folder='results/grouped',
    )

regression.apply()
```

### Continue, reload and explain
```python
import cloudpickle

# -- add 10 trials to the minimal example
regression = AutomatedRegression(
    y=y,
    X=X,
    n_trial=10,
    models_to_optimize=['bayesianridge', 'lightgbm'],
    write_folder='results/minimal',
    reload_study=True,
    overwrite_stacked_model=True,
    )

# -- the three steps of apply()
regression.model_hyperoptimise()
regression.model_select_best()
regression.model_evaluate()

# -- load the stacked model
with open('results/minimal/stacked_model.cloudpickle', 'rb') as f:
    model = cloudpickle.load(f)
model.predict(X)

# -- feature importance, needs shap and numeric features
shap_values, data = regression.model_feature_importance(n_train_points=50, n_test_points=50)
```

If a trial or model fails, automl gives an `OptimisationFailureWarning` and continues with the others.

## Development
```
python3 -m pip install -e ".[test]"
pytest -m "not slow"    # quick tests
pytest                  # all tests
```
