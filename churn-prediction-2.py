# ============================
# PART A – MODEL IMPLEMENTATION (WEEK 2)
# Telco Churn Dataset – NN & CNN
# ============================

# 1. IMPORT LIBRARIES
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (
    classification_report,
    accuracy_score,
    confusion_matrix,
    roc_curve,
    auc
)
from sklearn.ensemble import RandomForestClassifier

from imblearn.over_sampling import SMOTE

# Deep learning (Neural Network + CNN)
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, Dropout, Conv1D, MaxPooling1D, Flatten
from tensorflow.keras.callbacks import EarlyStopping

# For reproducibility (optional)
import tensorflow as tf
import random

np.random.seed(42)
random.seed(42)
tf.random.set_seed(42)

# ============================
# 2. DATA PREPARATION
# ============================

# Load dataset (same as Week 1)
df = pd.read_csv("WA_Fn-UseC_-Telco-Customer-Churn.csv")

# Convert TotalCharges to numeric and drop missing values
df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")
df = df.dropna(subset=["TotalCharges"])

# Drop customerID (identifier, not useful for prediction)
df = df.drop("customerID", axis=1)

# Encode binary Yes/No columns and gender
binary_cols = ["Partner", "Dependents", "PhoneService", "PaperlessBilling", "Churn"]
for col in binary_cols:
    df[col] = df[col].map({"Yes": 1, "No": 0})

df["gender"] = df["gender"].map({"Male": 1, "Female": 0})

# One-hot encode remaining categorical columns
cat_cols = df.select_dtypes(include="object").columns
df_encoded = pd.get_dummies(df, columns=cat_cols, drop_first=True, dtype=int)

# Separate features and target
X = df_encoded.drop("Churn", axis=1)
y = df_encoded["Churn"]

print("Final feature shape:", X.shape)
print("Target distribution:\n", y.value_counts())

# ============================
# 3. TRAIN/TEST SPLIT + SMOTE
# ============================

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

print("\nBefore SMOTE:")
print("y_train distribution:\n", y_train.value_counts())

# Apply SMOTE only on training data
smote = SMOTE(random_state=42)
X_train_smote, y_train_smote = smote.fit_resample(X_train, y_train)

print("\nAfter SMOTE:")
print("y_train_smote distribution:\n", y_train_smote.value_counts())

# ============================
# 4. FEATURE SCALING
#    (needed for NN & CNN)
# ============================

scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train_smote)
X_test_scaled = scaler.transform(X_test)

# For CNN (1D), we need 3D input: (samples, timesteps, channels)
n_features = X_train_scaled.shape[1]
X_train_cnn = X_train_scaled.reshape(-1, n_features, 1)
X_test_cnn = X_test_scaled.reshape(-1, n_features, 1)

print("\nShapes:")
print("X_train_scaled:", X_train_scaled.shape)
print("X_train_cnn:", X_train_cnn.shape)

# ============================
# 5. BASELINE: RANDOM FOREST
#    (from Week 1 for comparison)
# ============================

rf_model = RandomForestClassifier(random_state=42)
rf_model.fit(X_train_smote, y_train_smote)

y_pred_rf = rf_model.predict(X_test)
y_prob_rf = rf_model.predict_proba(X_test)[:, 1]

print("\n=== Random Forest Results (Baseline – Week 1) ===")
print(classification_report(y_test, y_pred_rf))
print("Accuracy:", accuracy_score(y_test, y_pred_rf))

# Confusion matrix
cm_rf = confusion_matrix(y_test, y_pred_rf)
sns.heatmap(cm_rf, annot=True, fmt="d", cmap="Blues")
plt.title("Random Forest – Confusion Matrix")
plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.show()

# ROC Curve
fpr_rf, tpr_rf, _ = roc_curve(y_test, y_prob_rf)
roc_auc_rf = auc(fpr_rf, tpr_rf)

plt.figure()
plt.plot(fpr_rf, tpr_rf, label=f"Random Forest (AUC = {roc_auc_rf:.3f})")
plt.plot([0, 1], [0, 1], "k--")
plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.title("ROC Curve – Random Forest")
plt.legend()
plt.show()

# ============================
# 6. MODEL 1: NEURAL NETWORK (MLP)
# ============================

# Define NN architecture
nn_model = Sequential([
    Dense(64, activation="relu", input_dim=n_features),
    Dropout(0.3),
    Dense(32, activation="relu"),
    Dropout(0.3),
    Dense(1, activation="sigmoid")  # binary classification
])

nn_model.compile(
    optimizer="adam",
    loss="binary_crossentropy",
    metrics=["accuracy"]
)

# Early stopping to prevent overfitting
early_stop = EarlyStopping(
    monitor="val_loss",
    patience=5,
    restore_best_weights=True
)

history_nn = nn_model.fit(
    X_train_scaled,
    y_train_smote,
    validation_split=0.2,
    epochs=10,
    batch_size=128,
    callbacks=[early_stop],
    verbose=1
)

# Evaluate on test set
y_prob_nn = nn_model.predict(X_test_scaled).ravel()
y_pred_nn = (y_prob_nn >= 0.5).astype(int)

print("\n=== Neural Network (MLP) Results ===")
print(classification_report(y_test, y_pred_nn))
print("Accuracy:", accuracy_score(y_test, y_pred_nn))

# Confusion matrix
cm_nn = confusion_matrix(y_test, y_pred_nn)
sns.heatmap(cm_nn, annot=True, fmt="d", cmap="Greens")
plt.title("Neural Network – Confusion Matrix")
plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.show()

# ROC Curve
fpr_nn, tpr_nn, _ = roc_curve(y_test, y_prob_nn)
roc_auc_nn = auc(fpr_nn, tpr_nn)

plt.figure()
plt.plot(fpr_nn, tpr_nn, label=f"Neural Network (AUC = {roc_auc_nn:.3f})")
plt.plot([0, 1], [0, 1], "k--")
plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.title("ROC Curve – Neural Network")
plt.legend()
plt.show()

# # ============================
# # 7. MODEL 2: 1D CONVOLUTIONAL NEURAL NETWORK (CNN)
# # ============================

cnn_model = Sequential([
    Conv1D(filters=32, kernel_size=3, activation="relu", input_shape=(n_features, 1)),
    MaxPooling1D(pool_size=2),
    Conv1D(filters=64, kernel_size=3, activation="relu"),
    MaxPooling1D(pool_size=2),
    Flatten(),
    Dense(32, activation="relu"),
    Dropout(0.3),
    Dense(1, activation="sigmoid")
])

cnn_model.compile(
    optimizer="adam",
    loss="binary_crossentropy",
    metrics=["accuracy"]
)

early_stop_cnn = EarlyStopping(
    monitor="val_loss",
    patience=5,
    restore_best_weights=True
)

history_cnn = cnn_model.fit(
    X_train_cnn,
    y_train_smote,
    validation_split=0.2,
    epochs=50,
    batch_size=64,
    callbacks=[early_stop_cnn],
    verbose=1
)

# Evaluate CNN
y_prob_cnn = cnn_model.predict(X_test_cnn).ravel()
y_pred_cnn = (y_prob_cnn >= 0.5).astype(int)

print("\n=== Convolutional Neural Network (1D CNN) Results ===")
print(classification_report(y_test, y_pred_cnn))
print("Accuracy:", accuracy_score(y_test, y_pred_cnn))

# Confusion matrix
cm_cnn = confusion_matrix(y_test, y_pred_cnn)
sns.heatmap(cm_cnn, annot=True, fmt="d", cmap="Oranges")
plt.title("CNN – Confusion Matrix")
plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.show()

# ROC Curve
fpr_cnn, tpr_cnn, _ = roc_curve(y_test, y_prob_cnn)
roc_auc_cnn = auc(fpr_cnn, tpr_cnn)

plt.figure()
plt.plot(fpr_rf, tpr_rf, label=f"Random Forest (AUC = {roc_auc_rf:.3f})")
plt.plot(fpr_nn, tpr_nn, label=f"Neural Network (AUC = {roc_auc_nn:.3f})")
plt.plot(fpr_cnn, tpr_cnn, label=f"CNN (AUC = {roc_auc_cnn:.3f})")
plt.plot([0, 1], [0, 1], "k--")
plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.title("ROC Curve – RF vs NN vs CNN")
plt.legend()
plt.show()

# ============================
# 8. SIMPLE TEXT COMPARISON SUMMARY
# ============================

print("\n=== Accuracy Comparison (Week 1 vs Week 2 Models) ===")
print(f"Random Forest Accuracy (baseline): {accuracy_score(y_test, y_pred_rf):.4f}")
print(f"Neural Network (MLP) Accuracy:     {accuracy_score(y_test, y_pred_nn):.4f}")
print(f"CNN (1D) Accuracy:                 {accuracy_score(y_test, y_pred_cnn):.4f}")

print("\nYou can use these printed metrics + confusion matrices + ROC curves")
print("to write your Week 2 comparison and reflection section.")
