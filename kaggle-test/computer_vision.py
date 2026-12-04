"""Kaggle Learn - Computer Vision practice on Fashion MNIST (GPU).
Convolutional Classifier / Convolution+ReLU / Max Pooling / Custom ConvNets / Data Augmentation."""
import json, os, time
import pandas as pd
import numpy as np
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score

results = {"tensorflow_version": tf.__version__}
gpus = tf.config.list_physical_devices("GPU")
results["gpu_devices"] = [g.name for g in gpus]
tf.random.set_seed(0)
np.random.seed(0)

# Find fashion-mnist train csv
train_path = test_path = None
for root, dirs, files in os.walk("/kaggle/input"):
    for f in files:
        low = f.lower()
        if low.endswith(".csv") and "train" in low:
            train_path = os.path.join(root, f)
        if low.endswith(".csv") and "test" in low:
            test_path = os.path.join(root, f)
results["train_path"] = train_path
results["test_path"] = test_path

train = pd.read_csv(train_path)
results["train_shape"] = list(train.shape)
label_col = train.columns[0]
y_all = train[label_col].values
X_all = train.drop(columns=[label_col]).values.astype("float32") / 255.0
X_all = X_all.reshape(-1, 28, 28, 1)

X_train, X_val, y_train, y_val = train_test_split(X_all, y_all, test_size=0.1, random_state=0, stratify=y_all)
results["split"] = {"train": int(len(X_train)), "val": int(len(X_val))}

def train_model(model, augment=False, epochs=15, name="model"):
    model.compile(optimizer="adam", loss="sparse_categorical_crossentropy", metrics=["accuracy"])
    early = keras.callbacks.EarlyStopping(patience=3, restore_best_weights=True, monitor="val_accuracy")
    start = time.time()
    if augment:
        aug = keras.Sequential([
            layers.RandomFlip("horizontal"),
            layers.RandomRotation(0.1),
            layers.RandomZoom(0.1),
        ])
        aug_model = keras.Sequential([aug, model])
        aug_model.compile(optimizer="adam", loss="sparse_categorical_crossentropy", metrics=["accuracy"])
        hist = aug_model.fit(X_train, y_train, validation_data=(X_val, y_val),
                             epochs=epochs, batch_size=256, callbacks=[early], verbose=0)
        preds = np.argmax(aug_model.predict(X_val, verbose=0), axis=1)
    else:
        hist = model.fit(X_train, y_train, validation_data=(X_val, y_val),
                         epochs=epochs, batch_size=256, callbacks=[early], verbose=0)
        preds = np.argmax(model.predict(X_val, verbose=0), axis=1)
    elapsed = time.time() - start
    acc = float(accuracy_score(y_val, preds))
    results[f"{name}_val_accuracy"] = acc
    results[f"{name}_epochs"] = len(hist.history["loss"])
    results[f"{name}_seconds"] = round(elapsed, 1)
    return acc

# Lesson 1 baseline: dense classifier (no convolution)
dense_model = keras.Sequential([
    layers.Input(shape=(28, 28, 1)),
    layers.Flatten(),
    layers.Dense(256, activation="relu"),
    layers.Dense(10, activation="softmax"),
])
train_model(dense_model, name="dense_baseline")

# Lesson 2+3: convolution + ReLU + max pooling
cnn_simple = keras.Sequential([
    layers.Input(shape=(28, 28, 1)),
    layers.Conv2D(32, 3, activation="relu"),
    layers.MaxPooling2D(),
    layers.Conv2D(64, 3, activation="relu"),
    layers.MaxPooling2D(),
    layers.Flatten(),
    layers.Dense(128, activation="relu"),
    layers.Dense(10, activation="softmax"),
])
train_model(cnn_simple, name="cnn_conv_pool")

# Lesson 5: custom ConvNet (deeper, batch norm, dropout)
cnn_custom = keras.Sequential([
    layers.Input(shape=(28, 28, 1)),
    layers.Conv2D(32, 3, padding="same", activation="relu"),
    layers.BatchNormalization(),
    layers.Conv2D(32, 3, padding="same", activation="relu"),
    layers.MaxPooling2D(),
    layers.Dropout(0.25),
    layers.Conv2D(64, 3, padding="same", activation="relu"),
    layers.BatchNormalization(),
    layers.Conv2D(64, 3, padding="same", activation="relu"),
    layers.MaxPooling2D(),
    layers.Dropout(0.25),
    layers.Flatten(),
    layers.Dense(256, activation="relu"),
    layers.Dropout(0.5),
    layers.Dense(10, activation="softmax"),
])
train_model(cnn_custom, name="cnn_custom")

# Lesson 6: custom ConvNet + data augmentation
cnn_aug = keras.Sequential([
    layers.Input(shape=(28, 28, 1)),
    layers.Conv2D(32, 3, padding="same", activation="relu"),
    layers.BatchNormalization(),
    layers.Conv2D(32, 3, padding="same", activation="relu"),
    layers.MaxPooling2D(),
    layers.Dropout(0.25),
    layers.Conv2D(64, 3, padding="same", activation="relu"),
    layers.BatchNormalization(),
    layers.Conv2D(64, 3, padding="same", activation="relu"),
    layers.MaxPooling2D(),
    layers.Dropout(0.25),
    layers.Flatten(),
    layers.Dense(256, activation="relu"),
    layers.Dropout(0.5),
    layers.Dense(10, activation="softmax"),
])
train_model(cnn_aug, augment=True, name="cnn_custom_augmented")

with open("/kaggle/working/computer_vision_results.json", "w") as f:
    json.dump(results, f, ensure_ascii=False, indent=2)

print(json.dumps(results, ensure_ascii=False, indent=2))
