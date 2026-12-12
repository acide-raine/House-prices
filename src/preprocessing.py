"""Функции предобработки для проекта House Prices."""

import numpy as np
import pandas as pd
from src.config import (
    NA_AS_NONE_CAT,
    NA_AS_ZERO_NUM,
    ORDINAL_COLS,
    CATEGORICAL_NUMERICAL,
    TARGET_COL,
    ID_COL
)


def load_data(train_path: str, test_path: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Загрузить train и test данные.
    
    Args:
        train_path: Путь к train.csv
        test_path: Путь к test.csv
        
    Returns:
        Кортеж (train_df, test_df)
    """
    train_df = pd.read_csv(train_path)
    test_df = pd.read_csv(test_path)
    return train_df, test_df


def check_na_strings(df: pd.DataFrame) -> dict[str, int]:
    """Проверить, не преобразовались ли строки 'NA' в NaN.
    
    Args:
        df: DataFrame для проверки
        
    Returns:
        Словарь колонка -> количество строк 'NA'
    """
    na_counts = {}
    for col in df.select_dtypes(include=["object"]).columns:
        count = (df[col] == "NA").sum()
        if count > 0:
            na_counts[col] = count
    return na_counts


def clean_data(df: pd.DataFrame, is_train: bool = True) -> pd.DataFrame:
    """Очистка данных без fit-операций (одинаково для train и test).
    
    Args:
        df: Входной DataFrame
        is_train: Является ли это обучающими данными (влияет на удаление выбросов)
        
    Returns:
        Очищенный DataFrame
    """
    df = df.copy()
    
    # Категориальные NA -> "None"
    for col in NA_AS_NONE_CAT:
        if col in df.columns:
            df[col] = df[col].fillna("None")
    
    # Числовые NA -> 0
    for col in NA_AS_ZERO_NUM:
        if col in df.columns:
            df[col] = df[col].fillna(0)
    
    # Числовые-категориальные колонки в строку
    for col in CATEGORICAL_NUMERICAL:
        if col in df.columns:
            df[col] = df[col].astype(str)
    
    # MasVnrType: NA -> None
    if "MasVnrType" in df.columns:
        df["MasVnrType"] = df["MasVnrType"].fillna("None")
    
    # Electrical: заполнить модой
    if "Electrical" in df.columns:
        df["Electrical"] = df["Electrical"].fillna(df["Electrical"].mode()[0])
    
    # LotFrontage: заполнение медианой по neighbourhood (будет в pipeline)
    # Пока оставляем как NaN
    
    # Удалить колонку ID
    df = df.drop(columns=[ID_COL], errors="ignore")
    
    return df


def remove_outliers_train(df: pd.DataFrame, y: pd.Series, MIN_AREA_FROM_EDA: int, MAX_PRICE_FROM_EDA: int) -> tuple[pd.DataFrame, pd.Series]:
    """Удалить выбросы только из обучающей выборки.
    
    На основе GrLivArea vs SalePrice: удаляем дома с GrLivArea > 4000 и низкой ценой.
    
    Args:
        df: Обучающие признаки
        y: Обучающий таргет (log SalePrice)
        MIN_AREA_FROM_EDA : int минимальная площадь из EDA
        MAX_PRICE_FROM_EDA: int максимальная цена из EDA
        
    Returns:
        Кортеж (очищенный_df, очищенный_y)
    """
    # Известные выбросы из EDA: большая GrLivArea, но низкая цена
    mask = ~((df["GrLivArea"] > MIN_AREA_FROM_EDA) & (y < np.log(MAX_PRICE_FROM_EDA)))
    return df[mask].reset_index(drop=True), y[mask].reset_index(drop=True)


def get_feature_columns(df: pd.DataFrame) -> tuple[list[str], list[str], list[str]]:
    """Получить типы колонок для предобработки.
    
    Args:
        df: DataFrame
        
    Returns:
        Кортеж (numerical_cols, categorical_cols, ordinal_cols)
    """
    # Определить ординальные колонки, присутствующие в данных
    ordinal_present = [c for c in ORDINAL_COLS.keys() if c in df.columns]
    
    # Числовые колонки (исключая ординальные и числовые-категориальные)
    numerical_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    numerical_cols = [c for c in numerical_cols if c not in ordinal_present]
    numerical_cols = [c for c in numerical_cols if c not in CATEGORICAL_NUMERICAL]
    numerical_cols = [c for c in numerical_cols if c != TARGET_COL]
    
    # Категориальные колонки (object тип, исключая ординальные)
    categorical_cols = df.select_dtypes(include=["object"]).columns.tolist()
    categorical_cols = [c for c in categorical_cols if c not in ordinal_present]
    
    return numerical_cols, categorical_cols, ordinal_present


def log_target(y: pd.Series) -> np.ndarray:
    """Применить логарифмическое преобразование к таргету.
    
    Args:
        y: Значения таргета (SalePrice)
        
    Returns:
        Логарифмированный таргет
    """
    return np.log(y)


def exp_target(y_log: np.ndarray) -> np.ndarray:
    """Обратное логарифмическое преобразование.
    
    Args:
        y_log: Логарифмированный таргет
        
    Returns:
        Таргет в исходном масштабе
    """
    return np.exp(y_log)