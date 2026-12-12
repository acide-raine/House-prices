"""Пакет проекта House Prices."""

from src.config import *
from src.preprocessing import *
from src.models import *
from src.validation import *
from src.reporting import *

__all__ = [
    # Config constants
    "TRAIN_PATH", "TEST_PATH", "SAMPLE_SUBMISSION_PATH", "DATA_DESCRIPTION_PATH",
    "SUBMISSION_PATH", "DECISIONS_PATH", "CONCLUSIONS_PATH", "REPORT_PATH",
    "TARGET_COL", "ID_COL", "HOLD_OUT_SIZE", "RANDOM_STATE", "N_SPLITS", "N_REPEATS",
    "SCORING", "ADDITIONAL_SCORING", "DROP_COLS",
    "QUALITY_ORDER", "BASEMENT_EXPOSURE_ORDER", "BASEMENT_FINISH_ORDER",
    "FUNCTIONAL_ORDER", "PAVED_DRIVE_ORDER", "FENCE_ORDER", "GARAGE_FINISH_ORDER",
    "NA_AS_NONE_CAT", "NA_AS_ZERO_NUM", "ORDINAL_COLS", "CATEGORICAL_NUMERICAL", "MIN_AREA_FROM_EDA", "MAX_PRICE_FROM_EDA"
    # Preprocessing functions
    "load_data", "check_na_strings", "clean_data", "remove_outliers_train", "get_feature_columns",
    "log_target", "exp_target",
    # Models
    "get_preprocessing_pipeline", "get_dummy_pipeline", "get_ridge_pipeline",
    "get_lasso_pipeline", "get_elasticnet_pipeline", "to_int_or_none", "get_decision_tree_pipeline",
    "get_random_forest_pipeline", "get_catboost_pipeline", "count_lasso_zeros",
    # Validation
    "split_data", "get_cv_splitter", "evaluate_model", "get_oof_predictions",
    "grid_search", "randomized_search", "evaluate_on_holdout", "refit_on_full",
    # Reporting
    "init_decisions_log", "log_decision", "log_prediction", "format_results_table",
    "print_results_table", "save_submission", "write_conclusions", "write_report",]