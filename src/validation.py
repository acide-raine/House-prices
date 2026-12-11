"""Утилиты валидации для проекта House Prices."""

import numpy as np
import pandas as pd
from sklearn.model_selection import (
    train_test_split,
    RepeatedKFold,
    cross_validate,
    cross_val_predict,
    GridSearchCV,
    RandomizedSearchCV,
)
from sklearn.base import clone
from src.config import (
    HOLD_OUT_SIZE,
    RANDOM_STATE,
    N_SPLITS,
    N_REPEATS,
    SCORING,
    ADDITIONAL_SCORING,
)


def split_data(
    X: pd.DataFrame,
    y: pd.Series,
    test_size: float = HOLD_OUT_SIZE,
    random_state: int = RANDOM_STATE,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
    """Разделить данные на train и hold-out.
    
    Args:
        X: Признаки
        y: Таргет (в лог-шкале)
        test_size: Доля hold-out
        random_state: Random seed
        
    Returns:
        X_train, X_hold, y_train, y_hold
    """
    return train_test_split(X, y, test_size=test_size, random_state=random_state)


def get_cv_splitter(
    n_splits: int = N_SPLITS,
    n_repeats: int = N_REPEATS,
    random_state: int = RANDOM_STATE,
) -> RepeatedKFold:
    """Получить RepeatedKFold кросс-валидатор.
    
    Args:
        n_splits: Количество фолдов
        n_repeats: Количество повторов
        random_state: Random seed
        
    Returns:
        Объект RepeatedKFold
    """
    return RepeatedKFold(n_splits=n_splits, n_repeats=n_repeats, random_state=random_state)


def evaluate_model(
    model,
    X: pd.DataFrame,
    y: pd.Series,
    cv=None,
    scoring: str = SCORING,
    additional_scoring: list[str] | None = None,
    n_jobs: int = -1,
) -> dict[str, float]:
    """Оценить модель с кросс-валидацией.
    
    Args:
        model: Sklearn-совместимая модель/пайплайн
        X: Признаки
        y: Таргет
        cv: Кросс-валидатор (по умолчанию RepeatedKFold)
        scoring: Основная метрика
        additional_scoring: Дополнительные метрики
        n_jobs: Параллельные задания
        
    Returns:
        Словарь со средним и std для каждой метрики
    """
    if cv is None:
        cv = get_cv_splitter()
    
    if additional_scoring is None:
        additional_scoring = ADDITIONAL_SCORING
    
    all_scoring = [scoring] + additional_scoring
    
    results = cross_validate(
        model, X, y,
        cv=cv,
        scoring=all_scoring,
        n_jobs=n_jobs,
        error_score="raise",
        return_train_score=True,
    )
    
    output = {}
    for metric in all_scoring:
        test_scores = results[f"test_{metric}"]
        train_scores = results[f"train_{metric}"]
        
        # Для neg_root_mean_squared_error и neg_mean_absolute_error меняем знак
        if metric.startswith("neg_"):
            output[f"{metric}_mean"] = -test_scores.mean()
            output[f"{metric}_std"] = test_scores.std()
            output[f"{metric}_train_mean"] = -train_scores.mean()
        else:
            output[f"{metric}_mean"] = test_scores.mean()
            output[f"{metric}_std"] = test_scores.std()
            output[f"{metric}_train_mean"] = train_scores.mean()
    
    output["fit_time_mean"] = results["fit_time"].mean()
    output["fit_time_std"] = results["fit_time"].std()
    
    return output


def get_oof_predictions(
    model,
    X: pd.DataFrame,
    y: pd.Series,
    cv=None,
    n_jobs: int = -1,
) -> np.ndarray:
    """Получить out-of-fold предсказания.
    
    Args:
        model: Sklearn-совместимая модель/пайплайн
        X: Признаки
        y: Таргет
        cv: Кросс-валидатор
        n_jobs: Параллельные задания
        
    Returns:
        OOF предсказания (та же длина, что y)
    """
    if cv is None:
        cv = get_cv_splitter()
    
    return cross_val_predict(model, X, y, cv=cv, n_jobs=n_jobs)


def grid_search(
    model,
    param_grid: dict,
    X: pd.DataFrame,
    y: pd.Series,
    cv=None,
    scoring: str = SCORING,
    n_jobs: int = -1,
) -> GridSearchCV:
    """Запустить GridSearchCV.
    
    Args:
        model: Базовая модель/пайплайн
        param_grid: Сетка параметров
        X: Признаки
        y: Таргет
        cv: Кросс-валидатор
        scoring: Метрика
        n_jobs: Параллельные задания
        
    Returns:
        Обученный GridSearchCV объект
    """
    if cv is None:
        cv = get_cv_splitter()
    
    search = GridSearchCV(
        model,
        param_grid,
        cv=cv,
        scoring=scoring,
        n_jobs=n_jobs,
        error_score="raise",
        refit=True,
    )
    search.fit(X, y)
    return search


def randomized_search(
    model,
    param_distributions: dict,
    X: pd.DataFrame,
    y: pd.Series,
    cv=None,
    scoring: str = SCORING,
    n_iter: int = 50,
    n_jobs: int = -1,
    random_state: int = RANDOM_STATE,
) -> RandomizedSearchCV:
    """Запустить RandomizedSearchCV.
    
    Args:
        model: Базовая модель/пайплайн
        param_distributions: Распределения параметров
        X: Признаки
        y: Таргет
        cv: Кросс-валидатор
        scoring: Метрика
        n_iter: Количество итераций
        n_jobs: Параллельные задания
        random_state: Random seed
        
    Returns:
        Обученный RandomizedSearchCV объект
    """
    if cv is None:
        cv = get_cv_splitter()
    
    search = RandomizedSearchCV(
        model,
        param_distributions,
        n_iter=n_iter,
        cv=cv,
        scoring=scoring,
        n_jobs=n_jobs,
        error_score="raise",
        refit=True,
        random_state=random_state,
    )
    search.fit(X, y)
    return search


def evaluate_on_holdout(
    model,
    X_train: pd.DataFrame,
    y_train: pd.Series,
    X_hold: pd.DataFrame,
    y_hold: pd.Series,
) -> dict[str, float]:
    """Оценить модель на hold-out выборке.
    
    Args:
        model: Необученная модель/пайплайн
        X_train: Обучающие признаки
        y_train: Обучающий таргет
        X_hold: Hold-out признаки
        y_hold: Hold-out таргет
        
    Returns:
        Словарь с RMSE, MAE, R2 на hold-out
    """
    model.fit(X_train, y_train)
    y_pred = model.predict(X_hold)
    
    rmse = np.sqrt(np.mean((y_hold - y_pred) ** 2))
    mae = np.mean(np.abs(y_hold - y_pred))
    r2 = 1 - np.sum((y_hold - y_pred) ** 2) / np.sum((y_hold - y_hold.mean()) ** 2)
    
    return {"RMSE": rmse, "MAE": mae, "R2": r2}


def refit_on_full(
    model,
    X_full: pd.DataFrame,
    y_full: pd.Series,
):
    """Переобучить модель на полном обучающем наборе.
    
    Args:
        model: Необученная модель/пайплайн
        X_full: Полные обучающие признаки
        y_full: Полный обучающий таргет
        
    Returns:
        Обученная модель
    """
    return clone(model).fit(X_full, y_full)