import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, OneHotEncoder


TARGET_COLUMN = "Attrition"

DROP_COLUMNS = [
    "EmployeeNumber",
    "EmployeeCount",
    "Over18",
    "StandardHours"
]


def load_data(path):
    """Load the IBM HR dataset."""
    return pd.read_csv(path)


def clean_data(df):
    """Remove columns that are identifiers or contain no useful information."""

    df = df.copy()

    columns_to_drop = [
        column
        for column in DROP_COLUMNS
        if column in df.columns
    ]

    df = df.drop(columns=columns_to_drop)

    return df


def prepare_target(df):
    """Convert Attrition from Yes/No to 1/0."""

    df = df.copy()

    df[TARGET_COLUMN] = df[TARGET_COLUMN].map({
        "No": 0,
        "Yes": 1
    })

    return df


def split_data(df):
    """Separate features and target and perform stratified train-test split."""

    X = df.drop(columns=[TARGET_COLUMN])
    y = df[TARGET_COLUMN]

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.20,
        random_state=42,
        stratify=y
    )

    return X_train, X_test, y_train, y_test


def create_preprocessor(X_train):
    """Create preprocessing pipeline for numerical and categorical features."""

    numerical_features = X_train.select_dtypes(
        include=["int64", "float64"]
    ).columns.tolist()

    categorical_features = X_train.select_dtypes(
        include=["object"]
    ).columns.tolist()

    numerical_transformer = StandardScaler()

    categorical_transformer = OneHotEncoder(
        handle_unknown="ignore",
        sparse_output=False
    )

    preprocessor = ColumnTransformer(
        transformers=[
            (
                "num",
                numerical_transformer,
                numerical_features
            ),
            (
                "cat",
                categorical_transformer,
                categorical_features
            )
        ]
    )

    return preprocessor