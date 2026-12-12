"""Конфигурация проекта House Prices."""

from pathlib import Path

# Корень проекта
PROJECT_ROOT = Path(__file__).parent.parent
DATA_DIR = PROJECT_ROOT / "Data"

# Файлы данных
TRAIN_PATH = DATA_DIR / "train.csv"
TEST_PATH = DATA_DIR / "test.csv"
SAMPLE_SUBMISSION_PATH = DATA_DIR / "sample_submission.csv"
DATA_DESCRIPTION_PATH = DATA_DIR / "data_description.txt"

# Выходные файлы
SUBMISSION_PATH = PROJECT_ROOT / "submission.csv"
DECISIONS_PATH = PROJECT_ROOT / "decisions.md"
CONCLUSIONS_PATH = PROJECT_ROOT / "conclusions.md"
REPORT_PATH = PROJECT_ROOT / "report.md"

# Таргет
TARGET_COL = "SalePrice"
ID_COL = "Id"

# Валидация
HOLD_OUT_SIZE = 0.2
RANDOM_STATE = 42
N_SPLITS = 5
N_REPEATS = 3

# Метрики
SCORING = "neg_root_mean_squared_error"
ADDITIONAL_SCORING = ["neg_mean_absolute_error", "r2"]

# Признаки для удаления
DROP_COLS = [ID_COL]

# Порядки для ординальных признаков
QUALITY_ORDER = ["Po", "Fa", "TA", "Gd", "Ex"]
BASEMENT_EXPOSURE_ORDER = ["No", "Mn", "Av", "Gd"]
BASEMENT_FINISH_ORDER = ["Unf", "LwQ", "Rec", "BLQ", "ALQ", "GLQ"]
FUNCTIONAL_ORDER = ["Sal", "Sev", "Maj2", "Maj1", "Mod", "Min2", "Min1", "Typ"]
PAVED_DRIVE_ORDER = ["N", "P", "Y"]
FENCE_ORDER = ["NA", "MnWw", "GdWo", "MnPrv", "GdPrv"]
GARAGE_FINISH_ORDER = ["NA", "Unf", "RFn", "Fin"]

# Колонки с осмысленными пропусками (NA = None)
NA_AS_NONE_CAT = [
    "Alley", "BsmtQual", "BsmtCond", "BsmtExposure", "BsmtFinType1",
    "BsmtFinType2", "FireplaceQu", "GarageType", "GarageFinish",
    "GarageQual", "GarageCond", "PoolQC", "Fence", "MiscFeature"
]

NA_AS_ZERO_NUM = [
    "MasVnrArea", "BsmtFinSF1", "BsmtFinSF2", "BsmtUnfSF", "TotalBsmtSF",
    "BsmtFullBath", "BsmtHalfBath", "GarageCars", "GarageArea",
    "GarageYrBlt", "WoodDeckSF", "OpenPorchSF", "EnclosedPorch",
    "3SsnPorch", "ScreenPorch", "PoolArea", "MiscVal"
]

# Ординальные колонки
ORDINAL_COLS = {
    "ExterQual": QUALITY_ORDER,
    "ExterCond": QUALITY_ORDER,
    "BsmtQual": QUALITY_ORDER,
    "BsmtCond": QUALITY_ORDER,
    "HeatingQC": QUALITY_ORDER,
    "KitchenQual": QUALITY_ORDER,
    "FireplaceQu": QUALITY_ORDER,
    "GarageQual": QUALITY_ORDER,
    "GarageCond": QUALITY_ORDER,
    "PoolQC": QUALITY_ORDER,
    "BsmtExposure": BASEMENT_EXPOSURE_ORDER,
    "BsmtFinType1": BASEMENT_FINISH_ORDER,
    "BsmtFinType2": BASEMENT_FINISH_ORDER,
    "Functional": FUNCTIONAL_ORDER,
    "PavedDrive": PAVED_DRIVE_ORDER,
    "Fence": FENCE_ORDER,
    "GarageFinish": GARAGE_FINISH_ORDER,
}

# Числовые колонки, которые на самом деле категориальные
CATEGORICAL_NUMERICAL = ["MSSubClass", "MoSold", "YrSold"]

MIN_AREA_FROM_EDA = 4000
MAX_PRICE_FROM_EDA = 200000