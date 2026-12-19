import json
import random
import time
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import tensorflow as tf
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from tensorflow.keras import layers, models

# -----------------------------
# Configuration
# -----------------------------
DATA_DIR = Path(r"C:\Users\ARYA SREE ASHOK\OneDrive\Desktop\EyeRov")
OUT_DIR = DATA_DIR / "mobilenetv2_tf_results"
IMG_SIZE = (224, 224)
BATCH_SIZE = 16
EPOCHS = 15
LEARNING_RATE = 1e-3
SEED = 42


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    tf.random.set_seed(seed)


def load_datasets(data_dir: Path, img_size: tuple[int, int], batch_size: int):
    train_ds = tf.keras.utils.image_dataset_from_directory(
        data_dir / "train",
        labels="inferred",
        label_mode="int",
        image_size=img_size,
        batch_size=batch_size,
        shuffle=True,
        seed=SEED,
    )
    val_ds = tf.keras.utils.image_dataset_from_directory(
        data_dir / "validation",
        labels="inferred",
        label_mode="int",
        image_size=img_size,
        batch_size=batch_size,
        shuffle=False,
    )
    test_ds = tf.keras.utils.image_dataset_from_directory(
        data_dir / "test",
        labels="inferred",
        label_mode="int",
        image_size=img_size,
        batch_size=batch_size,
        shuffle=False,
    )

    if not (train_ds.class_names == val_ds.class_names == test_ds.class_names):
        raise ValueError(
            f"Class mismatch: train={train_ds.class_names}, "
            f"val={val_ds.class_names}, test={test_ds.class_names}"
        )

    class_names = train_ds.class_names
    autotune = tf.data.AUTOTUNE
    train_ds = train_ds.cache().prefetch(buffer_size=autotune)
    val_ds = val_ds.cache().prefetch(buffer_size=autotune)
    test_ds = test_ds.cache().prefetch(buffer_size=autotune)
    return train_ds, val_ds, test_ds, class_names


def build_model(img_size: tuple[int, int], num_classes: int) -> tf.keras.Model:
    data_augmentation = tf.keras.Sequential(
        [
            layers.RandomFlip("horizontal"),
            layers.RandomZoom(0.1),
            layers.RandomContrast(0.1),
        ],
        name="data_augmentation",
    )

    base_model = tf.keras.applications.MobileNetV2(
        input_shape=(img_size[0], img_size[1], 3),
        include_top=False,
        weights="imagenet",
    )
    base_model.trainable = False

    inputs = layers.Input(shape=(img_size[0], img_size[1], 3))
    x = data_augmentation(inputs)
    # Identical to mobilenet_v2.preprocess_input: [0, 255] -> [-1, 1]
    x = layers.Rescaling(scale=1.0 / 127.5, offset=-1.0)(x)
    x = base_model(x, training=False)
    x = layers.GlobalAveragePooling2D()(x)
    x = layers.Dropout(0.2)(x)
    outputs = layers.Dense(num_classes, activation="softmax")(x)

    return models.Model(inputs, outputs, name="MobileNetV2_Activity")


def collect_test_arrays(test_ds):
    images = []
    labels = []
    for batch_x, batch_y in test_ds:
        images.append(batch_x.numpy())
        labels.append(batch_y.numpy())
    return np.concatenate(images, axis=0), np.concatenate(labels, axis=0)


def measure_inference_time(model, x_test: np.ndarray, warmup: int = 10):
    n = len(x_test)
    if n == 0:
        return 0.0, 0.0, 0.0

    # Warmup
    sample = tf.convert_to_tensor(x_test[:1])
    for _ in range(warmup):
        _ = model(sample, training=False)

    # Single-image latency (batch size = 1)
    start = time.perf_counter()
    for i in range(n):
        img = tf.convert_to_tensor(x_test[i : i + 1])
        _ = model(img, training=False)
    total_sec = time.perf_counter() - start

    avg_ms = (total_sec / n) * 1000.0
    fps = n / total_sec if total_sec > 0 else 0.0
    return total_sec, avg_ms, fps


def plot_training_curves(history, out_path: Path) -> None:
    epochs = range(1, len(history.history["accuracy"]) + 1)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))

    axes[0].plot(epochs, history.history["accuracy"], label="Train Acc")
    axes[0].plot(epochs, history.history["val_accuracy"], label="Val Acc")
    axes[0].set_title("Accuracy")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Accuracy")
    axes[0].set_ylim(0, 1.05)
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)

    axes[1].plot(epochs, history.history["loss"], label="Train Loss")
    axes[1].plot(epochs, history.history["val_loss"], label="Val Loss")
    axes[1].set_title("Loss")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Loss")
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)

    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def plot_confusion_matrix(cm: np.ndarray, class_names: list[str], out_path: Path) -> None:
    fig, ax = plt.subplots(figsize=(5, 4.5))
    im = ax.imshow(cm, interpolation="nearest", cmap=plt.cm.Blues)
    fig.colorbar(im, ax=ax)

    ax.set(
        xticks=np.arange(len(class_names)),
        yticks=np.arange(len(class_names)),
        xticklabels=class_names,
        yticklabels=class_names,
        title="Confusion Matrix (Test Set)",
        ylabel="True Label",
        xlabel="Predicted Label",
    )

    thresh = cm.max() / 2.0
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(
                j,
                i,
                format(cm[i, j], "d"),
                ha="center",
                va="center",
                color="white" if cm[i, j] > thresh else "black",
                fontsize=12,
            )

    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def main() -> None:
    set_seed(SEED)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    print(f"TensorFlow version: {tf.__version__}")
    print(f"GPUs available: {tf.config.list_physical_devices('GPU')}")

    train_ds, val_ds, test_ds, class_names = load_datasets(DATA_DIR, IMG_SIZE, BATCH_SIZE)
    print(f"Classes: {class_names}")

    model = build_model(IMG_SIZE, len(class_names))
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=LEARNING_RATE),
        loss=tf.keras.losses.SparseCategoricalCrossentropy(),
        metrics=["accuracy"],
    )

    total_params = model.count_params()
    trainable_params = int(sum(np.prod(v.shape) for v in model.trainable_weights))
    print(f"Parameters -> total: {total_params:,}, trainable: {trainable_params:,}")

    ckpt_path = OUT_DIR / "mobilenetv2_best.keras"
    checkpoint_cb = tf.keras.callbacks.ModelCheckpoint(
        filepath=str(ckpt_path),
        monitor="val_accuracy",
        mode="max",
        save_best_only=True,
        verbose=1,
    )

    train_start = time.perf_counter()
    history = model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=EPOCHS,
        callbacks=[checkpoint_cb],
    )
    training_time_sec = time.perf_counter() - train_start

    # Load best validation checkpoint
    best_model = tf.keras.models.load_model(str(ckpt_path))
    model_size_mb = ckpt_path.stat().st_size / (1024 * 1024)

    # Evaluate on test set
    x_test, y_true = collect_test_arrays(test_ds)
    y_prob = best_model.predict(x_test, batch_size=BATCH_SIZE, verbose=0)
    y_pred = np.argmax(y_prob, axis=1)

    best_epoch_idx = int(np.argmax(history.history["val_accuracy"]))
    best_train_acc = float(history.history["accuracy"][best_epoch_idx])
    best_val_acc = float(history.history["val_accuracy"][best_epoch_idx])

    test_acc = accuracy_score(y_true, y_pred)
    precision_macro = precision_score(y_true, y_pred, average="macro", zero_division=0)
    recall_macro = recall_score(y_true, y_pred, average="macro", zero_division=0)
    f1_macro = f1_score(y_true, y_pred, average="macro", zero_division=0)
    precision_weighted = precision_score(y_true, y_pred, average="weighted", zero_division=0)
    recall_weighted = recall_score(y_true, y_pred, average="weighted", zero_division=0)
    f1_weighted = f1_score(y_true, y_pred, average="weighted", zero_division=0)
    cm = confusion_matrix(y_true, y_pred)

    roc_auc = None
    specificity = None
    if len(class_names) == 2:
        roc_auc = float(roc_auc_score(y_true, y_prob[:, 1]))
        tn, fp, fn, tp = cm.ravel()
        specificity = float(tn / (tn + fp)) if (tn + fp) > 0 else 0.0

    total_inf_sec, avg_inf_ms, fps = measure_inference_time(best_model, x_test)

    # Save plots
    curves_path = OUT_DIR / "training_curves.png"
    cm_path = OUT_DIR / "confusion_matrix.png"
    plot_training_curves(history, curves_path)
    plot_confusion_matrix(cm, class_names, cm_path)

    print("\n================ FINAL METRICS ================")
    print(f"Best Epoch:                 {best_epoch_idx + 1}/{EPOCHS}")
    print(f"Training Accuracy (best):   {best_train_acc:.4f}")
    print(f"Validation Accuracy (best): {best_val_acc:.4f}")
    print(f"Test Accuracy:              {test_acc:.4f}")
    print(f"Precision (macro):          {precision_macro:.4f}")
    print(f"Recall (macro):             {recall_macro:.4f}")
    print(f"F1-score (macro):           {f1_macro:.4f}")
    print(f"Precision (weighted):       {precision_weighted:.4f}")
    print(f"Recall (weighted):          {recall_weighted:.4f}")
    print(f"F1-score (weighted):        {f1_weighted:.4f}")
    if roc_auc is not None:
        print(f"ROC-AUC ({class_names[1]}):        {roc_auc:.4f}")
        print(f"Specificity ({class_names[0]}):   {specificity:.4f}")
    print(f"Training Time:              {training_time_sec:.2f} s")
    print(f"Inference Time (total):     {total_inf_sec:.4f} s ({len(x_test)} images)")
    print(f"Inference Time (per image): {avg_inf_ms:.2f} ms ({fps:.2f} FPS)")
    print(f"Model Checkpoint Size:      {model_size_mb:.2f} MB")
    print("\nConfusion Matrix (rows=true, cols=pred):")
    print(cm)
    print("\nClassification Report:")
    print(classification_report(y_true, y_pred, target_names=class_names, zero_division=0))

    summary = {
        "framework": f"tensorflow {tf.__version__}",
        "classes": class_names,
        "best_epoch": best_epoch_idx + 1,
        "train_accuracy_at_best_epoch": best_train_acc,
        "val_accuracy_best": best_val_acc,
        "test_accuracy": float(test_acc),
        "precision_macro": float(precision_macro),
        "recall_macro": float(recall_macro),
        "f1_macro": float(f1_macro),
        "precision_weighted": float(precision_weighted),
        "recall_weighted": float(recall_weighted),
        "f1_weighted": float(f1_weighted),
        "roc_auc": roc_auc,
        "specificity": specificity,
        "training_time_sec": float(training_time_sec),
        "inference_total_sec": float(total_inf_sec),
        "inference_ms_per_image": float(avg_inf_ms),
        "inference_fps": float(fps),
        "total_params": int(total_params),
        "trainable_params": int(trainable_params),
        "model_size_mb": float(model_size_mb),
        "confusion_matrix": cm.tolist(),
    }
    (OUT_DIR / "metrics_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"\nSaved outputs to: {OUT_DIR}")


if __name__ == "__main__":
    main()
