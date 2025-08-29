# config.py
N_CLUSTERS = 4
SRC_CSV = "data/Refah08092025.csv"
MODEL_FILENAME = "data/refah-IWI-4means-model.joblib"

FEATURE_COLUMNS = [
    'Semployed_norm',
    'young_Semployed_norm',
    'Sincome_norm',
    'income1to10_norm',
    'hcr_rev_norm',
    'gini_rev_norm',
    'medical_norm',
    'Sloan_norm',
    'Sfinancialcost_norm',
    'Sstock_norm',
    'Ssupport1to3_norm'
]

TARGET_COLUMN = "index100"
REGRESSION_MODEL_FILENAME = "data/refah-welfare-regressor.joblib"