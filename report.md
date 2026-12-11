# House Prices — Advanced Regression Techniques: Отчёт

## Обзор

**Задача**: Регрессия — предсказание SalePrice домов в Амс, Айова.

**Метрика**: RMSE на log(SalePrice) (метрика Kaggle).

**Итоговая лучшая модель**: Lasso_tuned

**Результаты**:
- CV RMSE: 0.1112 ± 0.0103
- Hold-out RMSE: 0.1151
- Hold-out MAE: 0.0811
- Hold-out R²: 0.9215

**Структура проекта**:
```
House_Prices/
├── Data/
│   ├── train.csv
│   ├── test.csv
│   ├── sample_submission.csv
│   ├── data_description.txt
│   └── Agent_plan.md
├── src/
│   ├── __init__.py
│   ├── config.py
│   ├── preprocessing.py
│   ├── models.py
│   ├── validation.py
│   └── reporting.py
├── submission.csv
├── decisions.md
├── conclusions.md
└── report.md
```

**Порядок запуска**:
1. Открыть notebook `House_Prices.ipynb`
2. Выполнить ячейки последовательно (Shift+Enter)
3. В конце получите `submission.csv` в корне проекта

## Каталог функций

### config.py
Константы и настройки проекта: пути, параметры CV, списки колонок, порядки категорий.

### preprocessing.py
#### load_data
**Модуль**: src.preprocessing
**Сигнатура**: `load_data(train_path: str, test_path: str) -> tuple[pd.DataFrame, pd.DataFrame]`
**Задача**: Загрузка train и test CSV файлов.

#### clean_data
**Модуль**: src.preprocessing
**Сигнатура**: `clean_data(df: pd.DataFrame, is_train: bool = True) -> pd.DataFrame`
**Задача**: Очистка данных без fit-операций: NA→None для категорий, NA→0 для площадей, преобразование числовых-категориальных в строки, удаление Id.

#### remove_outliers_train
**Модуль**: src.preprocessing
**Сигнатура**: `remove_outliers_train(df: pd.DataFrame, y: pd.Series) -> tuple[pd.DataFrame, pd.Series]`
**Задача**: Удаление 2 выбросов (GrLivArea>4000 & Price<200k) только из train.

#### get_feature_columns
**Модуль**: src.preprocessing
**Сигнатура**: `get_feature_columns(df: pd.DataFrame) -> tuple[list[str], list[str], list[str]]`
**Задача**: Возврат списков (numerical, categorical, ordinal) колонок для ColumnTransformer.

#### log_target / exp_target
**Модуль**: src.preprocessing
**Сигнатура**: `log_target(y: pd.Series) -> np.ndarray`, `exp_target(y_log: np.ndarray) -> np.ndarray`
**Задача**: Лог/экспоненциальное преобразование таргета.

### models.py
#### get_preprocessing_pipeline
**Модуль**: src.models
**Сигнатура**: `get_preprocessing_pipeline(numerical_cols, categorical_cols, ordinal_cols, ordinal_categories) -> ColumnTransformer`
**Задача**: Построение ColumnTransformer с median imputer + StandardScaler для numerical, OneHotEncoder для categorical, OrdinalEncoder для ordinal.

#### get_*_pipeline
**Модуль**: src.models
**Сигнатура**: `get_ridge_pipeline(...)`, `get_lasso_pipeline(...)`, `get_elasticnet_pipeline(...)`, `get_decision_tree_pipeline(...)`, `get_random_forest_pipeline(...)`, `get_catboost_pipeline(...)`
**Задача**: Возврат полного Pipeline(preprocessor + model) для каждого алгоритма.

#### count_lasso_zeros
**Модуль**: src.models
**Сигнатура**: `count_lasso_zeros(model: Lasso) -> int`
**Задача**: Подсчёт нулевых коэффициентов в обученном Lasso.

### validation.py
#### split_data
**Модуль**: src.validation
**Сигнатура**: `split_data(X, y, test_size=0.2, random_state=42)`
**Задача**: Train/hold-out сплит.

#### get_cv_splitter
**Модуль**: src.validation
**Сигнатура**: `get_cv_splitter(n_splits=5, n_repeats=3, random_state=42) -> RepeatedKFold`
**Задача**: RepeatedKFold для стабильной CV на малом датасете.

#### evaluate_model
**Модуль**: src.validation
**Сигнатура**: `evaluate_model(model, X, y, cv, scoring, additional_scoring, n_jobs) -> dict`
**Задача**: Кросс-валидация с несколькими метриками, возвращает mean/std для test и train.

#### get_oof_predictions
**Модуль**: src.validation
**Сигнатура**: `get_oof_predictions(model, X, y, cv, n_jobs) -> np.ndarray`
**Задача**: Out-of-fold предсказания для анализа ошибок.

#### grid_search / randomized_search
**Модуль**: src.validation
**Сигнатура**: `grid_search(model, param_grid, X, y, cv, scoring, n_jobs)`, `randomized_search(model, param_distributions, X, y, cv, scoring, n_iter, n_jobs, random_state)`
**Задача**: Подбор гиперпараметров с CV.

#### evaluate_on_holdout
**Модуль**: src.validation
**Сигнатура**: `evaluate_on_holdout(model, X_train, y_train, X_hold, y_hold) -> dict`
**Задача**: Единоразовая оценка на hold-out.

#### refit_on_full
**Модуль**: src.validation
**Сигнатура**: `refit_on_full(model, X_full, y_full)`
**Задача**: Переобучение лучшей модели на train+hold-out для финального сабмита.

### reporting.py
#### init_decisions_log / log_decision / log_prediction
**Модуль**: src.reporting
**Задача**: Журнал решений для воспроизводимости.

#### format_results_table / print_results_table
**Модуль**: src.reporting
**Задача**: Форматирование таблиц сравнения моделей.

#### save_submission
**Модуль**: src.reporting
**Сигнатура**: `save_submission(test_ids, predictions, sample_submission_path, output_path) -> pd.DataFrame`
**Задача**: Создание валидного submission.csv.

#### write_conclusions / write_report
**Модуль**: src.reporting
**Задача**: Запись conclusions.md и report.md.

## Пайплайн целиком

```
Data (train.csv, test.csv)
    ↓
clean_data() — без fit: NA→None/0, типы, drop Id
    ↓
remove_outliers_train() — только train, 2 выброса
    ↓
log_target() — y_log = log(SalePrice)
    ↓
split_data() — 80/20 hold-out
    ↓
Pipeline(ColumnTransformer + Model) — ВСЕ fit внутри CV:
  - SimpleImputer(median) → StandardScaler (numerical)
  - SimpleImputer(constant) → OneHotEncoder (categorical)
  - SimpleImputer(constant) → OrdinalEncoder (ordinal)
    ↓
RepeatedKFold(5×3) — CV для всех моделей
    ↓
GridSearchCV / RandomizedSearchCV — тюнинг внутри CV
    ↓
Выбор лучшей модели по CV (до просмотра hold-out)
    ↓
evaluate_on_holdout() — ОДИН РАЗ
    ↓
refit_on_full() — train + hold-out
    ↓
predict(X_test) → exp() → submission.csv
```

**Где выучиваются статистики (fit)**:
- SimpleImputer, StandardScaler, OneHotEncoder, OrdinalEncoder — внутри ColumnTransformer внутри Pipeline на каждой train-части фолда.
- Никаких fit вне Pipeline — нет утечек.
- Hold-out не участвует в CV и подборе гиперпараметров.

## Результаты

| Model              | Key Settings                                                 | RMSE_val        | RMSE_holdout   | Comment       |
|:-------------------|:-------------------------------------------------------------|:----------------|:---------------|:--------------|
| Dummy (mean)       | strategy=mean                                                | 0.3967 ± 0.0179 | N/A            | Baseline      |
| Ridge              | alpha=23.357                                                 | 0.1124 ± 0.0106 | N/A            | Base          |
| Lasso              | alpha=0.0006                                                 | 0.1122 ± 0.0105 | N/A            | Base          |
| ElasticNet         | alpha=0.0010, l1=0.5                                         | 0.1112 ± 0.0104 | N/A            | Base          |
| Ridge_tuned        | alpha=23.357                                                 | 0.1123 ± 0.0105 | N/A            | Tuned         |
| Lasso_tuned        | alpha=0.0006                                                 | 0.1112 ± 0.0103 | 0.1151         | Tuned (FINAL) |
| ElasticNet_tuned   | alpha=0.0010, l1=0.5                                         | 0.1112 ± 0.0104 | N/A            | Tuned         |
| RandomForest_tuned | n_est=400, depth=None, min_split=2, min_leaf=2, max_feat=0.5 | 0.1356 ± 0.0127 | N/A            | Tuned         |

Hold-out (Lasso_tuned): RMSE=0.1151, MAE=0.0811, R²=0.9215

## Журнал решений

См. `decisions.md`. Ключевые решения:
1. **Пропуски**: NA в категориях = "None" (нет объекта), в площадях = 0. LotFrontage — импутер в Pipeline.
2. **Выбросы**: Удалены 2 дома (GrLivArea>4000, Price<200k) только из train.
3. **CV схема**: RepeatedKFold 5×3, hold-out 20%. Без стратификации.
4. **Ordinal encoding**: 17 упорядоченных признаков качества закодированы OrdinalEncoder.
5. **Feature engineering**: Протестировано 7 групп признаков — ни одна не дала значимого прироста (Δ < std).
6. **Финальная модель**: Lasso_tuned — лучшая по CV.

## Известные ограничения и что дальше

- Малый датасет (n=1458) → CV шумный (std≈0.01).
- Hold-out одна оценка.
- Не пробовали: стекинг, LightGBM/XGBoost, квантильная регрессия.
- Дальше: ансамбль лучших моделей, кластеризация Neighborhood, полиномиальные признаки.
