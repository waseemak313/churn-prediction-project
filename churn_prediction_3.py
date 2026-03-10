# ============================================================
# WEEK 3 - Telco Churn Prediction using RNN and LSTM
# ============================================================

# 1. IMPORT LIBRARIES
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    accuracy_score,
    roc_curve,
    auc
)

from imblearn.over_sampling import SMOTE

import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, Dropout, SimpleRNN, LSTM
from tensorflow.keras.callbacks import EarlyStopping

# For reproducibility
np.random.seed(42)
tf.random.set_seed(42)

# ============================================================
# 2. DATA LOADING & CLEANING  (same dataset as Week 1 & 2)
# ============================================================

df = pd.read_csv("WA_Fn-UseC_-Telco-Customer-Churn.csv")

print("Original shape:", df.shape)

# Convert TotalCharges to numeric and drop missing
df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")
df = df.dropna(subset=["TotalCharges"])

# Drop customerID
df = df.drop("customerID", axis=1)

# Binary mappings
binary_cols = ["Partner", "Dependents", "PhoneService",
               "PaperlessBilling", "Churn"]
for col in binary_cols:
    df[col] = df[col].map({"Yes": 1, "No": 0})

df["gender"] = df["gender"].map({"Male": 1, "Female": 0})

# One-hot encode remaining categorical columns
cat_cols = df.select_dtypes(include="object").columns
df_encoded = pd.get_dummies(df, columns=cat_cols, drop_first=True, dtype=int)

print("After encoding shape:", df_encoded.shape)

# ============================================================
# 3. TRAIN/TEST SPLIT + SCALING + SMOTE
# ============================================================

X = df_encoded.drop("Churn", axis=1)
y = df_encoded["Churn"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

print("\nTarget distribution:")
print(y.value_counts())

print("\nBefore SMOTE - y_train distribution:")
print(y_train.value_counts())

smote = SMOTE(random_state=42)
X_train_smote, y_train_smote = smote.fit_resample(X_train, y_train)

print("\nAfter SMOTE - y_train_smote distribution:")
print(y_train_smote.value_counts())

# Scale features
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train_smote)
X_test_scaled = scaler.transform(X_test)

n_features = X_train_scaled.shape[1]
print("\nNumber of features:", n_features)

# Reshape for RNN/LSTM: (samples, timesteps, features_per_step)
# Here we treat each sample as a sequence of length = n_features, with 1 feature per step
X_train_seq = np.expand_dims(X_train_scaled, axis=2)  # (N, n_features, 1)
X_test_seq = np.expand_dims(X_test_scaled, axis=2)    # (N_test, n_features, 1)

print("\nShapes:")
print("X_train_scaled:", X_train_scaled.shape)
print("X_train_seq:", X_train_seq.shape)
print("X_test_seq:", X_test_seq.shape)

# ============================================================
# 4. HELPER FUNCTIONS
# ============================================================

def plot_training_history(history, title_prefix=""):
    """Plot accuracy and loss curves for a Keras model."""
    # Accuracy
    plt.figure(figsize=(6, 4))
    plt.plot(history.history["accuracy"], label="Train Acc")
    plt.plot(history.history["val_accuracy"], label="Val Acc")
    plt.title(f"{title_prefix} Accuracy")
    plt.xlabel("Epoch")
    plt.ylabel("Accuracy")
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    plt.show()

    # Loss
    plt.figure(figsize=(6, 4))
    plt.plot(history.history["loss"], label="Train Loss")
    plt.plot(history.history["val_loss"], label="Val Loss")
    plt.title(f"{title_prefix} Loss")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    plt.show()


def evaluate_model(y_true, y_pred, y_prob, model_name="Model"):
    """Print metrics + plot confusion matrix and ROC curve."""
    print(f"\n=== {model_name} Results ===")
    print(classification_report(y_true, y_pred, digits=3))

    acc = accuracy_score(y_true, y_pred)
    print(f"Accuracy: {acc:.4f}")

    # Confusion matrix
    cm = confusion_matrix(y_true, y_pred)
    plt.figure(figsize=(5, 4))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues")
    plt.title(f"{model_name} - Confusion Matrix")
    plt.xlabel("Predicted")
    plt.ylabel("Actual")
    plt.tight_layout()
    plt.show()

    # ROC curve
    fpr, tpr, _ = roc_curve(y_true, y_prob)
    roc_auc = auc(fpr, tpr)

    plt.figure(figsize=(5, 4))
    plt.plot(fpr, tpr, label=f"{model_name} (AUC = {roc_auc:.3f})")
    plt.plot([0, 1], [0, 1], "k--")
    plt.title(f"ROC Curve - {model_name}")
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.legend()
    plt.tight_layout()
    plt.show()

    return acc, roc_auc


# Common EarlyStopping
early_stop = EarlyStopping(
    monitor="val_loss",
    patience=3,
    restore_best_weights=True
)

# ============================================================
# 5. MODEL 1 - SIMPLE RNN
# ============================================================

model_rnn = Sequential([
    SimpleRNN(
        units=64,
        activation="tanh",
        input_shape=(n_features, 1)
    ),
    Dropout(0.3),
    Dense(32, activation="relu"),
    Dense(1, activation="sigmoid")
])

model_rnn.compile(
    optimizer="adam",
    loss="binary_crossentropy",
    metrics=["accuracy"]
)

print("\n\nTraining Simple RNN...")
history_rnn = model_rnn.fit(
    X_train_seq,
    y_train_smote,
    validation_split=0.2,
    epochs=20,
    batch_size=128,
    callbacks=[early_stop],
    verbose=1
)

plot_training_history(history_rnn, title_prefix="Simple RNN")

# Predictions
y_prob_rnn = model_rnn.predict(X_test_seq).ravel()
y_pred_rnn = (y_prob_rnn >= 0.5).astype(int)

acc_rnn, auc_rnn = evaluate_model(
    y_test, y_pred_rnn, y_prob_rnn, model_name="Simple RNN"
)

# ============================================================
# 6. MODEL 2 - LSTM
# ============================================================

model_lstm = Sequential([
    LSTM(
        units=64,
        input_shape=(n_features, 1),
        return_sequences=False
    ),
    Dropout(0.3),
    Dense(32, activation="relu"),
    Dense(1, activation="sigmoid")
])

model_lstm.compile(
    optimizer="adam",
    loss="binary_crossentropy",
    metrics=["accuracy"]
)

print("\n\nTraining LSTM...")
history_lstm = model_lstm.fit(
    X_train_seq,
    y_train_smote,
    validation_split=0.2,
    epochs=20,
    batch_size=128,
    callbacks=[early_stop],
    verbose=1
)

plot_training_history(history_lstm, title_prefix="LSTM")

# Predictions
y_prob_lstm = model_lstm.predict(X_test_seq).ravel()
y_pred_lstm = (y_prob_lstm >= 0.5).astype(int)

acc_lstm, auc_lstm = evaluate_model(
    y_test, y_pred_lstm, y_prob_lstm, model_name="LSTM"
)

# ============================================================
# 7. COMBINED ROC CURVE (RNN vs LSTM)
# ============================================================

fpr_rnn, tpr_rnn, _ = roc_curve(y_test, y_prob_rnn)
fpr_lstm, tpr_lstm, _ = roc_curve(y_test, y_prob_lstm)

plt.figure(figsize=(6, 4))
plt.plot(fpr_rnn, tpr_rnn, label=f"Simple RNN (AUC = {auc_rnn:.3f})")
plt.plot(fpr_lstm, tpr_lstm, label=f"LSTM (AUC = {auc_lstm:.3f})")
plt.plot([0, 1], [0, 1], "k--")
plt.title("ROC Curve - Simple RNN vs LSTM")
plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.legend()
plt.tight_layout()
plt.show()

# ============================================================
# 8. TEXT SUMMARY / COMPARISON
# ============================================================

print("\n==== Accuracy & AUC Summary (Week 3) ====")
print(f"Simple RNN - Accuracy: {acc_rnn:.4f}, AUC: {auc_rnn:.4f}")
print(f"LSTM      - Accuracy: {acc_lstm:.4f}, AUC: {auc_lstm:.4f}")

# OPTIONAL: if you want to compare with previous weeks directly in code,
# you can plug in the numbers you observed earlier:
rf_acc_week1   = 0.7783   # Random Forest (Week 1 baseline)
nn_acc_week2   = 0.7846   # MLP from Week 2
cnn_acc_week2  = 0.7846   # CNN from Week 2

rf_auc_week1   = 0.814    # RF AUC from your Week 2 run
nn_auc_week2   = 0.822    # MLP AUC
cnn_auc_week2  = 0.826    # CNN AUC

print("\n==== Cross-Week Accuracy Comparison ====")
print(f"Week 1  - Random Forest   : Acc = {rf_acc_week1:.4f}, AUC = {rf_auc_week1:.4f}")
print(f"Week 2  - Neural Network  : Acc = {nn_acc_week2:.4f}, AUC = {nn_auc_week2:.4f}")
print(f"Week 2  - CNN (1D)        : Acc = {cnn_acc_week2:.4f}, AUC = {cnn_auc_week2:.4f}")
print(f"Week 3  - Simple RNN      : Acc = {acc_rnn:.4f}, AUC = {auc_rnn:.4f}")
print(f"Week 3  - LSTM            : Acc = {acc_lstm:.4f}, AUC = {auc_lstm:.4f}")

print("\nUse these printed values, confusion matrices, and ROC curves")
print("to write your Week 3 comparison and reflection section.")
