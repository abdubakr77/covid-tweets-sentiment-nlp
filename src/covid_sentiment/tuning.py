"""Hyperparameter tuning with Optuna on the fixed train / validation split."""
import optuna
from sklearn.base import clone
from sklearn.metrics import f1_score

from . import config

# One line per trial is too much for 12 searches, the progress bar is enough
optuna.logging.set_verbosity(optuna.logging.WARNING)


def tune(model, space, X_train, y_train, X_val, y_val, n_trials, seed=config.SEED):
    """Search the settings of one model with Optuna and return the study.

    space(trial) returns the settings to try, as {name: trial.suggest_...(name, ...)}, with the same
    names set_params uses. Every trial trains a copy of model on train and is scored by macro F1 on
    validation. The TPE sampler starts with random tries, then tries more around the settings that
    scored well. study.best_params holds the best settings, study.best_value their macro F1.
    """
    def objective(trial):
        fitted = clone(model).set_params(**space(trial)).fit(X_train, y_train)
        return f1_score(y_val, fitted.predict(X_val), average="macro")

    study = optuna.create_study(direction="maximize", sampler=optuna.samplers.TPESampler(seed=seed))
    study.optimize(objective, n_trials=n_trials, show_progress_bar=True)
    return study
