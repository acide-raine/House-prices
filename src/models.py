"""Определение моделей и пайплайнов для проекта House Prices."""

import numpy as np
import pandas as pd
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, OneHotEncoder, OrdinalEncoder
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge, Lasso, ElasticNet
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.dummy import DummyRegressor

try:
    from catboost import CatBoostRegressor
    CATBOOST_AVAILABLE = True
except ImportError:
    CATBOOST_AVAILABLE = False


def get_preprocessing_pipeline(
    numerical_cols: list[str],
    categorical_cols: list[str],
    ordinal_cols: list[str],
    ordinal_categories: dict[str, list[str]],
) -> ColumnTransformer:
    """Создать ColumnTransformer для предобработки.
    
    Args:
        numerical_cols: Список числовых колонок
        categorical_cols: Список категориальных колонок
        ordinal_cols: Список ординальных колонок
        ordinal_categories: Словарь колонка -> упорядоченные категории
        
    Returns:
        ColumnTransformer для предобработки
    """
    # Числовой пайплайн
    numerical_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ])
    
    # Категориальный пайплайн (one-hot)
    categorical_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="constant", fill_value="missing")),
        ("encoder", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
    ])
    
    # Ординальный пайплайн
    ordinal_categories_list = [ordinal_categories[col] for col in ordinal_cols]
    ordinal_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="constant", fill_value="None")),
        ("encoder", OrdinalEncoder(categories=ordinal_categories_list, handle_unknown="use_encoded_value", unknown_value=-1)),
    ])
    
    transformers = []
    if numerical_cols:
        transformers.append(("num", numerical_pipeline, numerical_cols))
    if categorical_cols:
        transformers.append(("cat", categorical_pipeline, categorical_cols))
    if ordinal_cols:
        transformers.append(("ord", ordinal_pipeline, ordinal_cols))
    
    return ColumnTransformer(transformers, remainder="drop", verbose_feature_names_out=False)


def get_dummy_pipeline() -> Pipeline:
    """Получить базовый пайплайн с DummyRegressor."""
    return Pipeline([
        ("model", DummyRegressor(strategy="mean")),
    ])


def get_ridge_pipeline(
    numerical_cols: list[str],
    categorical_cols: list[str],
    ordinal_cols: list[str],
    ordinal_categories: dict[str, list[str]],
    alpha: float = 1.0,
) -> Pipeline:
    """Получить пайплайн с Ridge регрессией."""
    preprocessor = get_preprocessing_pipeline(
        numerical_cols, categorical_cols, ordinal_cols, ordinal_categories
    )
    return Pipeline([
        ("preprocessor", preprocessor),
        ("model", Ridge(alpha=alpha, random_state=42)),
    ])


def get_lasso_pipeline(
    numerical_cols: list[str],
    categorical_cols: list[str],
    ordinal_cols: list[str],
    ordinal_categories: dict[str, list[str]],
    alpha: float = 1.0,
) -> Pipeline:
    """Получить пайплайн с Lasso регрессией."""
    preprocessor = get_preprocessing_pipeline(
        numerical_cols, categorical_cols, ordinal_cols, ordinal_categories
    )
    return Pipeline([
        ("preprocessor", preprocessor),
        ("model", Lasso(alpha=alpha, random_state=42, max_iter=10000)),
    ])


def get_elasticnet_pipeline(
    numerical_cols: list[str],
    categorical_cols: list[str],
    ordinal_cols: list[str],
    ordinal_categories: dict[str, list[str]],
    alpha: float = 1.0,
    l1_ratio: float = 0.5,
) -> Pipeline:
    """Получить пайплайн с ElasticNet регрессией."""
    preprocessor = get_preprocessing_pipeline(
        numerical_cols, categorical_cols, ordinal_cols, ordinal_categories
    )
    return Pipeline([
        ("preprocessor", preprocessor),
        ("model", ElasticNet(alpha=alpha, l1_ratio=l1_ratio, random_state=42, max_iter=10000)),
    ])

def to_int_or_none(x):
    """Получить глубину дерева в int или None"""
    return None if pd.isna(x) else int(x)

def get_decision_tree_pipeline(
    numerical_cols: list[str],
    categorical_cols: list[str],
    ordinal_cols: list[str],
    ordinal_categories: dict[str, list[str]],
    max_depth: int | None = None,
) -> Pipeline:
    """Получить пайплайн с Decision Tree."""
    preprocessor = get_preprocessing_pipeline(
        numerical_cols, categorical_cols, ordinal_cols, ordinal_categories
    )
    return Pipeline([
        ("preprocessor", preprocessor),
        ("model", DecisionTreeRegressor(max_depth=max_depth, random_state=42)),
    ])


def get_random_forest_pipeline(
    numerical_cols: list[str],
    categorical_cols: list[str],
    ordinal_cols: list[str],
    ordinal_categories: dict[str, list[str]],
    n_estimators: int = 100,
    max_depth: int | None = None,
) -> Pipeline:
    """Получить пайплайн с Random Forest."""
    preprocessor = get_preprocessing_pipeline(
        numerical_cols, categorical_cols, ordinal_cols, ordinal_categories
    )
    return Pipeline([
        ("preprocessor", preprocessor),
        ("model", RandomForestRegressor(
            n_estimators=n_estimators,
            max_depth=max_depth,
            random_state=42,
            n_jobs=1,
        )),
    ])


def get_catboost_pipeline(
    numerical_cols: list[str],
    categorical_cols: list[str],
    ordinal_cols: list[str],
    ordinal_categories: dict[str, list[str]],
    iterations: int = 1000,
    learning_rate: float = 0.05,
    depth: int = 6,
    l2_leaf_reg: float = 3.0,
) -> Pipeline | None:
    """Получить пайплайн с CatBoost.
    
    CatBoost работает с категориями нативно, поэтому используем упрощённую предобработку.
    """
    if not CATBOOST_AVAILABLE:
        return None
    
    # Для CatBoost нужно только заполнить пропуски
    # Категориальные признаки передаются в fit()
    all_cols = numerical_cols + categorical_cols + ordinal_cols
    
    cat_features_indices = [
        i for i, col in enumerate(all_cols)
        if col in categorical_cols or col in ordinal_cols
    ]
    
    simple_preprocessor = ColumnTransformer([
        ("num", SimpleImputer(strategy="median"), numerical_cols),
        ("cat", SimpleImputer(strategy="constant", fill_value="missing"), categorical_cols + ordinal_cols),
    ], remainder="drop")
    
    return Pipeline([("preprocessor", simple_preprocessor),
                    ("model", CatBoostRegressor(
                        iterations=iterations,
                        learning_rate=learning_rate,
                        depth=depth,
                        l2_leaf_reg=l2_leaf_reg,
                        random_seed=42,
                        verbose=False,
                        thread_count=1,
                    )),
                ]), cat_features_indices


def count_lasso_zeros(model: Lasso) -> int:
    """Подсчёт нулевых коэффициентов в Lasso модели."""
    return int(np.sum(np.abs(model.coef_) < 1e-10))