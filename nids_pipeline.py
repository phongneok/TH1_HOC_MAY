"""
=============================================================================
CASE STUDY: Phát hiện xâm nhập mạng bằng DNN và 1D-CNN
Dataset: UNSW-NB15

BẢN ĐÃ SỬA THEO YÊU CẦU:
1) Tiền xử lý có kiểm tra missing value, infinite value và xử lý rõ ràng.
2) Mã hóa categorical nhất quán giữa train/test bằng OrdinalEncoder.
3) Chuẩn hóa bằng StandardScaler, fit trên train và transform trên test.
4) Có SMOTE để cân bằng dữ liệu huấn luyện, chỉ áp dụng trên tập train sau khi split validation.
5) Sửa lớp cuối DNN và CNN thành Dense(2, activation='softmax') cho bài toán 2 lớp.
6) Đánh giá đầy đủ: Accuracy, Precision, Recall, F1-score, Confusion Matrix, ROC-AUC.
=============================================================================
"""

import os
import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.compose import ColumnTransformer
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    confusion_matrix, classification_report, roc_curve, auc
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OrdinalEncoder, StandardScaler

import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import (
    Dense, Dropout, BatchNormalization,
    Conv1D, MaxPooling1D, GlobalAveragePooling1D
)
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau
from tensorflow.keras.optimizers import Adam

# Nếu máy chưa cài imbalanced-learn thì chương trình vẫn chạy, chỉ bỏ qua SMOTE.
try:
    from imblearn.over_sampling import SMOTE
    HAS_SMOTE = True
except Exception:
    HAS_SMOTE = False

# ─────────────────────────────────────────────
# 0. CẤU HÌNH CHUNG
# ─────────────────────────────────────────────
SEED = 42
np.random.seed(SEED)
tf.random.set_seed(SEED)

RESULT_DIR = "results"
os.makedirs(RESULT_DIR, exist_ok=True)

TRAIN_PATH = "UNSW_NB15_training-set.csv"
TEST_PATH = "UNSW_NB15_testing-set.csv"

N_FEATURES = 8
USE_SMOTE = True        # Đổi thành False nếu không muốn dùng SMOTE
EPOCHS = 50
BATCH_SIZE = 512

# ─────────────────────────────────────────────
# 1. LOAD DỮ LIỆU
# ─────────────────────────────────────────────
print("=" * 70)
print("1. LOAD DỮ LIỆU UNSW-NB15")
print("=" * 70)

df_train = pd.read_csv(TRAIN_PATH)
df_test = pd.read_csv(TEST_PATH)

print(f"Training set: {df_train.shape}")
print(f"Testing set : {df_test.shape}")
print("\nPhân phối nhãn train:")
print(df_train["label"].value_counts())

if "attack_cat" in df_train.columns:
    print("\nCác loại tấn công train:")
    print(df_train["attack_cat"].value_counts())

# ─────────────────────────────────────────────
# 2. KIỂM TRA VÀ TIỀN XỬ LÝ DỮ LIỆU
# ─────────────────────────────────────────────
print("\n" + "=" * 70)
print("2. KIỂM TRA MISSING VALUE + TIỀN XỬ LÝ")
print("=" * 70)

def report_missing(df, name):
    """In ra số lượng missing value của dataframe."""
    total_missing = df.isnull().sum().sum()
    print(f"\n{name} - Tổng missing value: {total_missing}")
    missing_by_col = df.isnull().sum()
    missing_by_col = missing_by_col[missing_by_col > 0].sort_values(ascending=False)
    if len(missing_by_col) > 0:
        print(missing_by_col)
    else:
        print("Không có missing value.")

report_missing(df_train, "TRAIN")
report_missing(df_test, "TEST")

def clean_dataframe(df):
    """Xóa cột không dùng, thay infinite bằng NaN để imputer xử lý."""
    df = df.copy()

    # id chỉ là mã dòng, attack_cat là nhãn đa lớp; bài này phân loại nhị phân bằng label.
    df.drop(columns=["id", "attack_cat"], inplace=True, errors="ignore")

    # Thay vô cực bằng NaN để xử lý cùng missing value.
    df.replace([np.inf, -np.inf], np.nan, inplace=True)

    return df

df_train_clean = clean_dataframe(df_train)
df_test_clean = clean_dataframe(df_test)

X_train_raw = df_train_clean.drop(columns=["label"])
y_train = df_train_clean["label"].astype(int)

X_test_raw = df_test_clean.drop(columns=["label"])
y_test = df_test_clean["label"].astype(int)

# Xác định cột categorical và numerical tự động.
cat_cols = X_train_raw.select_dtypes(include=["object", "category"]).columns.tolist()
num_cols = [c for c in X_train_raw.columns if c not in cat_cols]

print(f"\nSố cột numerical   : {len(num_cols)}")
print(f"Số cột categorical : {len(cat_cols)} -> {cat_cols}")

# Pipeline tiền xử lý:
# - Numerical: điền missing bằng median rồi chuẩn hóa.
# - Categorical: điền missing bằng most_frequent rồi mã hóa OrdinalEncoder.
# handle_unknown giúp test có giá trị mới vẫn không lỗi.
preprocessor = ColumnTransformer(
    transformers=[
        ("num", Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler())
        ]), num_cols),
        ("cat", Pipeline([
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("encoder", OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1)),
            ("scaler", StandardScaler())
        ]), cat_cols)
    ],
    remainder="drop"
)

X_train_scaled = preprocessor.fit_transform(X_train_raw)
X_test_scaled = preprocessor.transform(X_test_raw)

# Lấy lại tên feature sau tiền xử lý theo đúng thứ tự trong ColumnTransformer.
feature_names = num_cols + cat_cols

print(f"\nSố đặc trưng sau tiền xử lý: {len(feature_names)}")
print(f"Train samples: {X_train_scaled.shape[0]}")
print(f"Test samples : {X_test_scaled.shape[0]}")

# ─────────────────────────────────────────────
# 3. LỰA CHỌN ĐẶC TRƯNG BẰNG EXTRA TREES
# ─────────────────────────────────────────────
print("\n" + "=" * 70)
print("3. LỰA CHỌN ĐẶC TRƯNG BẰNG EXTRA TREES CLASSIFIER")
print("=" * 70)

etc = ExtraTreesClassifier(n_estimators=100, random_state=SEED, n_jobs=-1)
etc.fit(X_train_scaled, y_train)

importances = etc.feature_importances_
indices = np.argsort(importances)[::-1]
top_indices = indices[:N_FEATURES]
top_features = [feature_names[i] for i in top_indices]

print(f"Top {N_FEATURES} đặc trưng quan trọng nhất:")
for rank, idx in enumerate(top_indices, 1):
    print(f"{rank:2d}. {feature_names[idx]:25s} importance={importances[idx]:.4f}")

plt.figure(figsize=(10, 6))
sns.barplot(x=importances[top_indices], y=top_features, orient="h")
plt.xlabel("Feature Importance")
plt.ylabel("Feature")
plt.title(f"Top {N_FEATURES} Features - Extra Trees Classifier")
plt.tight_layout()
plt.savefig(f"{RESULT_DIR}/feature_importance.png", dpi=150, bbox_inches="tight")
plt.close()

X_train_top = X_train_scaled[:, top_indices]
X_test_top = X_test_scaled[:, top_indices]

# ─────────────────────────────────────────────
# 4. CHIA TRAIN/VALIDATION VÀ ÁP DỤNG SMOTE
# ─────────────────────────────────────────────
print("\n" + "=" * 70)
print("4. CHIA VALIDATION VÀ CÂN BẰNG DỮ LIỆU BẰNG SMOTE")
print("=" * 70)

# DNN dùng top 8 features.
X_train_dnn, X_val_dnn, y_train_dnn, y_val_dnn = train_test_split(
    X_train_top, y_train,
    test_size=0.2,
    random_state=SEED,
    stratify=y_train
)

# CNN dùng toàn bộ features.
X_train_cnn_full, X_val_cnn_full, y_train_cnn, y_val_cnn = train_test_split(
    X_train_scaled, y_train,
    test_size=0.2,
    random_state=SEED,
    stratify=y_train
)

if USE_SMOTE and HAS_SMOTE:
    print("Áp dụng SMOTE cho tập train của DNN và CNN...")
    smote = SMOTE(random_state=SEED)
    X_train_dnn, y_train_dnn = smote.fit_resample(X_train_dnn, y_train_dnn)
    X_train_cnn_full, y_train_cnn = smote.fit_resample(X_train_cnn_full, y_train_cnn)
else:
    print("Không áp dụng SMOTE. Nếu muốn dùng, hãy cài: pip install imbalanced-learn")

print("\nPhân phối nhãn DNN train sau xử lý:")
print(pd.Series(y_train_dnn).value_counts())
print("\nPhân phối nhãn CNN train sau xử lý:")
print(pd.Series(y_train_cnn).value_counts())

# Reshape cho Conv1D: (samples, timesteps/features, channels)
X_train_cnn = X_train_cnn_full.reshape(-1, X_train_cnn_full.shape[1], 1)
X_val_cnn = X_val_cnn_full.reshape(-1, X_val_cnn_full.shape[1], 1)
X_test_cnn = X_test_scaled.reshape(-1, X_test_scaled.shape[1], 1)

# ─────────────────────────────────────────────
# 5. XÂY DỰNG MÔ HÌNH DNN - OUTPUT SOFTMAX 2 LỚP
# ─────────────────────────────────────────────
print("\n" + "=" * 70)
print("5. MÔ HÌNH DNN - 8 ĐẶC TRƯNG")
print("=" * 70)

def build_dnn(input_dim):
    model = Sequential([
        Dense(256, activation="relu", input_shape=(input_dim,)),
        BatchNormalization(),
        Dropout(0.3),

        Dense(128, activation="relu"),
        BatchNormalization(),
        Dropout(0.3),

        Dense(64, activation="relu"),
        BatchNormalization(),
        Dropout(0.2),

        Dense(32, activation="relu"),
        Dropout(0.2),

        # Lớp cuối sửa thành 2 neuron + softmax cho 2 lớp: Normal và Attack.
        Dense(2, activation="softmax")
    ], name="DNN_NIDS")

    model.compile(
        optimizer=Adam(learning_rate=0.001),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"]
    )
    return model

dnn_model = build_dnn(N_FEATURES)
dnn_model.summary()

callbacks_dnn = [
    EarlyStopping(monitor="val_loss", patience=10, restore_best_weights=True, verbose=1),
    ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=5, verbose=1)
]

history_dnn = dnn_model.fit(
    X_train_dnn, y_train_dnn,
    validation_data=(X_val_dnn, y_val_dnn),
    epochs=EPOCHS,
    batch_size=BATCH_SIZE,
    callbacks=callbacks_dnn,
    verbose=1
)

# ─────────────────────────────────────────────
# 6. XÂY DỰNG MÔ HÌNH 1D-CNN - OUTPUT SOFTMAX 2 LỚP
# ─────────────────────────────────────────────
print("\n" + "=" * 70)
print("6. MÔ HÌNH 1D-CNN - TOÀN BỘ ĐẶC TRƯNG")
print("=" * 70)

def build_cnn(input_shape):
    model = Sequential([
        Conv1D(64, kernel_size=3, activation="relu", padding="same", input_shape=input_shape),
        BatchNormalization(),
        MaxPooling1D(pool_size=2),
        Dropout(0.3),

        Conv1D(128, kernel_size=3, activation="relu", padding="same"),
        BatchNormalization(),
        MaxPooling1D(pool_size=2),
        Dropout(0.3),

        Conv1D(256, kernel_size=3, activation="relu", padding="same"),
        BatchNormalization(),
        GlobalAveragePooling1D(),
        Dropout(0.2),

        Dense(128, activation="relu"),
        BatchNormalization(),
        Dropout(0.2),

        # Lớp cuối sửa thành 2 neuron + softmax cho 2 lớp: Normal và Attack.
        Dense(2, activation="softmax")
    ], name="CNN_1D_NIDS")

    model.compile(
        optimizer=Adam(learning_rate=0.001),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"]
    )
    return model

cnn_model = build_cnn((X_train_cnn.shape[1], 1))
cnn_model.summary()

callbacks_cnn = [
    EarlyStopping(monitor="val_loss", patience=10, restore_best_weights=True, verbose=1),
    ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=5, verbose=1)
]

history_cnn = cnn_model.fit(
    X_train_cnn, y_train_cnn,
    validation_data=(X_val_cnn, y_val_cnn),
    epochs=EPOCHS,
    batch_size=BATCH_SIZE,
    callbacks=callbacks_cnn,
    verbose=1
)

# ─────────────────────────────────────────────
# 7. ĐÁNH GIÁ MÔ HÌNH
# ─────────────────────────────────────────────
print("\n" + "=" * 70)
print("7. ĐÁNH GIÁ MÔ HÌNH")
print("=" * 70)

def evaluate_model(model, X_test_data, y_true, name):
    y_prob = model.predict(X_test_data, verbose=0)
    y_pred = np.argmax(y_prob, axis=1)
    attack_prob = y_prob[:, 1]

    acc = accuracy_score(y_true, y_pred)
    prec = precision_score(y_true, y_pred, zero_division=0)
    rec = recall_score(y_true, y_pred, zero_division=0)
    f1 = f1_score(y_true, y_pred, zero_division=0)
    cm = confusion_matrix(y_true, y_pred)

    print(f"\n── {name} ──")
    print(f"Accuracy : {acc:.4f}")
    print(f"Precision: {prec:.4f}")
    print(f"Recall   : {rec:.4f}")
    print(f"F1-score : {f1:.4f}")
    print("\nClassification Report:")
    print(classification_report(y_true, y_pred, target_names=["Normal", "Attack"], zero_division=0))

    return {
        "name": name,
        "acc": acc,
        "prec": prec,
        "rec": rec,
        "f1": f1,
        "cm": cm,
        "prob": attack_prob,
        "pred": y_pred
    }

results_dnn = evaluate_model(dnn_model, X_test_top, y_test, "DNN (8 features + softmax)")
results_cnn = evaluate_model(cnn_model, X_test_cnn, y_test, "1D-CNN (all features + softmax)")

# ─────────────────────────────────────────────
# 8. VẼ BIỂU ĐỒ
# ─────────────────────────────────────────────
print("\n" + "=" * 70)
print("8. VẼ BIỂU ĐỒ KẾT QUẢ")
print("=" * 70)

def plot_learning_curves(history, model_name):
    plt.figure(figsize=(8, 5))
    plt.plot(history.history["loss"], label="Training Loss")
    plt.plot(history.history["val_loss"], label="Validation Loss")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.title(f"Loss Curve - {model_name}")
    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(f"{RESULT_DIR}/loss_curve_{model_name}.png", dpi=150, bbox_inches="tight")
    plt.close()

    plt.figure(figsize=(8, 5))
    plt.plot(history.history["accuracy"], label="Training Accuracy")
    plt.plot(history.history["val_accuracy"], label="Validation Accuracy")
    plt.xlabel("Epoch")
    plt.ylabel("Accuracy")
    plt.title(f"Accuracy Curve - {model_name}")
    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(f"{RESULT_DIR}/accuracy_curve_{model_name}.png", dpi=150, bbox_inches="tight")
    plt.close()

plot_learning_curves(history_dnn, "DNN")
plot_learning_curves(history_cnn, "CNN")

def plot_confusion_matrix(result):
    cm = result["cm"]
    name = result["name"]
    tn, fp, fn, tp = cm.ravel()

    plt.figure(figsize=(8, 6))
    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=["Normal (0)", "Attack (1)"],
        yticklabels=["Normal (0)", "Attack (1)"]
    )
    plt.xlabel("Predicted Label")
    plt.ylabel("True Label")
    plt.title(f"Confusion Matrix - {name}")
    plt.figtext(0.5, 0.01, f"TN={tn:,}   FP={fp:,}   FN={fn:,}   TP={tp:,}", ha="center")
    plt.tight_layout(rect=[0, 0.05, 1, 1])

    safe_name = name.replace(" ", "_").replace("/", "_").replace("+", "")
    plt.savefig(f"{RESULT_DIR}/confusion_matrix_{safe_name}.png", dpi=150, bbox_inches="tight")
    plt.close()

    print(f"\n{name} - Công thức đánh giá:")
    print(f"Accuracy  = (TP + TN) / (TP + TN + FP + FN) = ({tp} + {tn}) / ({tp} + {tn} + {fp} + {fn}) = {result['acc']:.4f}")
    print(f"Precision = TP / (TP + FP) = {tp} / ({tp} + {fp}) = {result['prec']:.4f}")
    print(f"Recall    = TP / (TP + FN) = {tp} / ({tp} + {fn}) = {result['rec']:.4f}")
    print(f"F1-score  = 2 * Precision * Recall / (Precision + Recall) = {result['f1']:.4f}")

plot_confusion_matrix(results_dnn)
plot_confusion_matrix(results_cnn)

# So sánh hiệu suất
metrics = ["Accuracy", "Precision", "Recall", "F1-Score"]
dnn_vals = [results_dnn["acc"], results_dnn["prec"], results_dnn["rec"], results_dnn["f1"]]
cnn_vals = [results_cnn["acc"], results_cnn["prec"], results_cnn["rec"], results_cnn["f1"]]

x = np.arange(len(metrics))
width = 0.35

plt.figure(figsize=(10, 6))
plt.bar(x - width / 2, dnn_vals, width, label="DNN")
plt.bar(x + width / 2, cnn_vals, width, label="1D-CNN")
plt.xticks(x, metrics)
plt.ylim(0, 1.05)
plt.ylabel("Score")
plt.title("So sánh DNN và 1D-CNN trên UNSW-NB15")
plt.legend()
plt.grid(axis="y", alpha=0.3)
plt.tight_layout()
plt.savefig(f"{RESULT_DIR}/model_comparison.png", dpi=150, bbox_inches="tight")
plt.close()

# ROC Curve + AUC
fpr_dnn, tpr_dnn, _ = roc_curve(y_test, results_dnn["prob"])
auc_dnn = auc(fpr_dnn, tpr_dnn)

fpr_cnn, tpr_cnn, _ = roc_curve(y_test, results_cnn["prob"])
auc_cnn = auc(fpr_cnn, tpr_cnn)

plt.figure(figsize=(8, 6))
plt.plot(fpr_dnn, tpr_dnn, label=f"DNN AUC = {auc_dnn:.4f}")
plt.plot(fpr_cnn, tpr_cnn, label=f"1D-CNN AUC = {auc_cnn:.4f}")
plt.plot([0, 1], [0, 1], "k--", label="Random")
plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.title("ROC Curve")
plt.legend(loc="lower right")
plt.grid(alpha=0.3)
plt.tight_layout()
plt.savefig(f"{RESULT_DIR}/roc_curve.png", dpi=150, bbox_inches="tight")
plt.close()

# ─────────────────────────────────────────────
# 9. BẢNG SO SÁNH TỔNG HỢP VÀ LƯU MODEL
# ─────────────────────────────────────────────
print("\n" + "=" * 70)
print("9. BẢNG SO SÁNH TỔNG HỢP")
print("=" * 70)

summary_df = pd.DataFrame({
    "Model": ["DNN (8 features + SMOTE + softmax)", "1D-CNN (all features + SMOTE + softmax)"],
    "Accuracy": [results_dnn["acc"], results_cnn["acc"]],
    "Precision": [results_dnn["prec"], results_cnn["prec"]],
    "Recall": [results_dnn["rec"], results_cnn["rec"]],
    "F1-Score": [results_dnn["f1"], results_cnn["f1"]],
    "AUC": [auc_dnn, auc_cnn]
})

print(summary_df.to_string(index=False))
summary_df.to_csv(f"{RESULT_DIR}/summary_table.csv", index=False)

# Lưu danh sách đặc trưng được chọn.
pd.DataFrame({
    "rank": range(1, N_FEATURES + 1),
    "feature": top_features,
    "importance": importances[top_indices]
}).to_csv(f"{RESULT_DIR}/top_features.csv", index=False)

# Lưu model theo định dạng keras mới.
dnn_model.save(f"{RESULT_DIR}/dnn_model.keras")
cnn_model.save(f"{RESULT_DIR}/cnn_model.keras")

print("\nĐã lưu kết quả trong thư mục results/:")
print("- feature_importance.png")
print("- loss_curve_DNN.png, loss_curve_CNN.png")
print("- accuracy_curve_DNN.png, accuracy_curve_CNN.png")
print("- confusion_matrix_*.png")
print("- model_comparison.png")
print("- roc_curve.png")
print("- summary_table.csv")
print("- top_features.csv")
print("- dnn_model.keras, cnn_model.keras")
print("\nHOÀN THÀNH!")
