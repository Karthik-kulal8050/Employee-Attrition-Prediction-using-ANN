import os
import random
import joblib
import numpy as np

from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    roc_auc_score,
    precision_recall_curve
)

import tensorflow as tf

from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Input, Dense, Dropout
from tensorflow.keras.callbacks import EarlyStopping

from src.preprocessing import (
    load_data,
    clean_data,
    prepare_target,
    split_data,
    create_preprocessor
)


# ==========================================
# CONFIGURATION
# ==========================================

DATA_PATH = "data/WA_Fn-UseC_-HR-Employee-Attrition.csv"

ARTIFACT_DIR = "artifacts"

MODEL_PATH = os.path.join(
    ARTIFACT_DIR,
    "employee_attrition_ann.keras"
)

PREPROCESSOR_PATH = os.path.join(
    ARTIFACT_DIR,
    "preprocessor.pkl"
)

THRESHOLD_PATH = os.path.join(
    ARTIFACT_DIR,
    "threshold.txt"
)

SEED = 42


# ==========================================
# REPRODUCIBILITY
# ==========================================

np.random.seed(SEED)
random.seed(SEED)
tf.random.set_seed(SEED)


# ==========================================
# CREATE ARTIFACT DIRECTORY
# ==========================================

os.makedirs(
    ARTIFACT_DIR,
    exist_ok=True
)


# ==========================================
# LOAD DATA
# ==========================================

print("=" * 50)
print("Employee Attrition ANN Training")
print("=" * 50)

df = load_data(DATA_PATH)

print(
    "Original dataset shape:",
    df.shape
)


# ==========================================
# CLEAN DATA
# ==========================================

df = clean_data(df)

df = prepare_target(df)

print(
    "Cleaned dataset shape:",
    df.shape
)


# ==========================================
# TRAIN / TEST SPLIT
# ==========================================

X_train_full, X_test, y_train_full, y_test = split_data(
    df
)


# ==========================================
# TRAIN / VALIDATION SPLIT
# ==========================================

X_train, X_val, y_train, y_val = train_test_split(
    X_train_full,
    y_train_full,
    test_size=0.20,
    random_state=SEED,
    stratify=y_train_full
)

print("\nData split:")
print(
    "Training   :",
    X_train.shape
)

print(
    "Validation :",
    X_val.shape
)

print(
    "Testing    :",
    X_test.shape
)


# ==========================================
# PREPROCESSING
# ==========================================

preprocessor = create_preprocessor(
    X_train
)

# Fit ONLY on training data
X_train_processed = preprocessor.fit_transform(
    X_train
)

# Transform validation and test
X_val_processed = preprocessor.transform(
    X_val
)

X_test_processed = preprocessor.transform(
    X_test
)

print("\nProcessed data:")
print(
    "Training   :",
    X_train_processed.shape
)

print(
    "Validation :",
    X_val_processed.shape
)

print(
    "Testing    :",
    X_test_processed.shape
)


# ==========================================
# BUILD ANN
# ==========================================

input_features = X_train_processed.shape[1]

model = Sequential([

    Input(
        shape=(input_features,)
    ),

    Dense(
        32,
        activation="relu"
    ),

    Dropout(0.3),

    Dense(
        16,
        activation="relu"
    ),

    Dropout(0.2),

    Dense(
        1,
        activation="sigmoid"
    )
])


# ==========================================
# COMPILE MODEL
# ==========================================

model.compile(
    optimizer="adam",
    loss="binary_crossentropy",
    metrics=["accuracy"]
)


# ==========================================
# EARLY STOPPING
# ==========================================

early_stopping = EarlyStopping(
    monitor="val_loss",
    patience=5,
    restore_best_weights=True
)


# ==========================================
# TRAIN MODEL
# ==========================================

print("\nTraining ANN...")

history = model.fit(
    X_train_processed,
    y_train,
    validation_data=(
        X_val_processed,
        y_val
    ),
    epochs=50,
    batch_size=32,
    callbacks=[early_stopping],
    verbose=1
)

print(
    "\nEpochs trained:",
    len(history.history["loss"])
)


# ==========================================
# VALIDATION THRESHOLD SELECTION
# ==========================================

y_val_prob = model.predict(
    X_val_processed,
    verbose=0
).ravel()

precision_val, recall_val, thresholds_val = (
    precision_recall_curve(
        y_val,
        y_val_prob
    )
)

# precision_recall_curve returns
# one extra precision/recall value
# compared with thresholds.

f1_scores = (
    2 * precision_val[:-1] * recall_val[:-1]
) / (
    precision_val[:-1]
    + recall_val[:-1]
    + 1e-8
)

best_index = np.argmax(
    f1_scores
)

best_threshold = thresholds_val[
    best_index
]

print("\nValidation threshold:")
print(
    "Best Threshold:",
    best_threshold
)

print(
    "Best Validation Precision:",
    precision_val[best_index]
)

print(
    "Best Validation Recall:",
    recall_val[best_index]
)

print(
    "Best Validation F1:",
    f1_scores[best_index]
)


# ==========================================
# FINAL TEST PREDICTIONS
# ==========================================

y_test_prob = model.predict(
    X_test_processed,
    verbose=0
).ravel()

y_test_pred = (
    y_test_prob >= best_threshold
).astype(int)


# ==========================================
# FINAL TEST EVALUATION
# ==========================================

print("\n" + "=" * 50)
print("FINAL TEST RESULTS")
print("=" * 50)

accuracy = accuracy_score(
    y_test,
    y_test_pred
)

print(
    "Accuracy:",
    accuracy
)

print("\nClassification Report:")

print(
    classification_report(
        y_test,
        y_test_pred,
        target_names=[
            "No Attrition",
            "Attrition"
        ]
    )
)

print("\nConfusion Matrix:")

print(
    confusion_matrix(
        y_test,
        y_test_pred
    )
)

roc_auc = roc_auc_score(
    y_test,
    y_test_prob
)

print(
    "\nROC-AUC:",
    roc_auc
)


# ==========================================
# SAVE MODEL
# ==========================================

model.save(
    MODEL_PATH
)

print(
    "\nModel saved to:",
    MODEL_PATH
)


# ==========================================
# SAVE PREPROCESSOR
# ==========================================

joblib.dump(
    preprocessor,
    PREPROCESSOR_PATH
)

print(
    "Preprocessor saved to:",
    PREPROCESSOR_PATH
)


# ==========================================
# SAVE THRESHOLD
# ==========================================

with open(
    THRESHOLD_PATH,
    "w"
) as file:

    file.write(
        str(best_threshold)
    )

print(
    "Threshold saved to:",
    THRESHOLD_PATH
)


# ==========================================
# COMPLETE
# ==========================================

print(
    "\nTraining completed successfully!"
)