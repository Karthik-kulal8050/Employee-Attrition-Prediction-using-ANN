import sys

sys.path.append("..")

from src.preprocessing import (
    load_data,
    clean_data,
    prepare_target,
    split_data,
    create_preprocessor
)
DATA_PATH = "data/WA_Fn-UseC_-HR-Employee-Attrition.csv"

df = load_data(DATA_PATH)

print("Original shape:", df.shape)

df = clean_data(df)

print("After cleaning:", df.shape)
print(df.columns.tolist())

df = prepare_target(df)

print(df["Attrition"].value_counts())
X_train, X_test, y_train, y_test = split_data(df)

print("X_train:", X_train.shape)
print("X_test :", X_test.shape)
print("y_train:", y_train.shape)
print("y_test :", y_test.shape)

preprocessor = create_preprocessor(X_train)

X_train_processed = preprocessor.fit_transform(X_train)

X_test_processed = preprocessor.transform(X_test)

print(
    "Processed training:",
    X_train_processed.shape
)

print(
    "Processed testing:",
    X_test_processed.shape
)