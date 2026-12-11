"""Утилиты отчётности для проекта House Prices."""

import pandas as pd
import numpy as np
from pathlib import Path
from src.config import DECISIONS_PATH, CONCLUSIONS_PATH, REPORT_PATH


def init_decisions_log() -> None:
    """Инициализировать файл журнала решений decisions.md."""
    content = "# Журнал решений\n\n"
    content += "Формат: Шаг | Решение | Альтернативы | Обоснование\n\n"
    Path(DECISIONS_PATH).write_text(content, encoding="utf-8")


def log_decision(step: str, decision: str, alternatives: str, justification: str) -> None:
    """Записать решение в decisions.md.
    
    Args:
        step: Номер/название шага
        decision: Принятое решение
        alternatives: Рассмотренные альтернативы
        justification: Обоснование с данными/цифрами
    """
    with open(DECISIONS_PATH, "a", encoding="utf-8") as f:
        f.write(f"## {step}\n")
        f.write(f"- **Решение**: {decision}\n")
        f.write(f"- **Альтернативы**: {alternatives}\n")
        f.write(f"- **Обоснование**: {justification}\n\n")


def log_prediction(step: str, prediction: str, actual: str | None = None) -> None:
    """Записать прогноз перед запуском эксперимента.
    
    Args:
        step: Название шага
        prediction: Прогнозируемый результат
        actual: Фактический результат (заполняется после запуска)
    """
    with open(DECISIONS_PATH, "a", encoding="utf-8") as f:
        f.write(f"### Прогноз: {step}\n")
        f.write(f"- **Прогноз**: {prediction}\n")
        if actual:
            f.write(f"- **Факт**: {actual}\n")
            f.write(f"- **Расхождение**: {actual} vs {prediction}\n")
        f.write("\n")


def format_results_table(results: dict[str, dict]) -> pd.DataFrame:
    """Сформировать таблицу сравнения моделей.
    
    Args:
        results: Словарь model_name -> словарь метрик
        
    Returns:
        Отформатированный DataFrame
    """
    rows = []
    for name, metrics in results.items():
        row = {"Model": name}
        row.update(metrics)
        rows.append(row)
    
    df = pd.DataFrame(rows)
    # Сортировка по RMSE
    if "neg_root_mean_squared_error_mean" in df.columns:
        df = df.sort_values("neg_root_mean_squared_error_mean")
    return df


def print_results_table(results: dict[str, dict]) -> None:
    """Вывести отформатированную таблицу результатов."""
    df = format_results_table(results)
    pd.set_option("display.max_columns", None)
    pd.set_option("display.width", 200)
    pd.set_option("display.float_format", lambda x: f"{x:.4f}")
    print(df.to_string(index=False))


def save_submission(
    test_ids: pd.Series,
    predictions: np.ndarray,
    sample_submission_path: str,
    output_path: str,
) -> pd.DataFrame:
    """Создать файл сабмита.
    
    Args:
        test_ids: ID тестовой выборки
        predictions: Предсказанные SalePrice (не лог)
        sample_submission_path: Путь к sample submission
        output_path: Путь для сохранения
        
    Returns:
        DataFrame сабмита
    """
    submission = pd.DataFrame({
        "Id": test_ids,
        "SalePrice": predictions
    })
    
    # Проверка формата
    sample = pd.read_csv(sample_submission_path)
    assert len(submission) == len(sample), f"Несовпадение строк: {len(submission)} vs {len(sample)}"
    assert list(submission.columns) == ["Id", "SalePrice"], "Несовпадение колонок"
    assert submission["SalePrice"].notna().all(), "NaN в предсказаниях"
    assert (submission["SalePrice"] > 0).all(), "Неположительные предсказания"
    assert np.isfinite(submission["SalePrice"]).all(), "Бесконечные предсказания"
    
    submission.to_csv(output_path, index=False)
    return submission


def write_conclusions(conclusions: str) -> None:
    """Записать conclusions.md."""
    Path(CONCLUSIONS_PATH).write_text(conclusions, encoding="utf-8")


def write_report(report: str) -> None:
    """Записать report.md."""
    Path(REPORT_PATH).write_text(report, encoding="utf-8")