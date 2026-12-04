"""Kaggle Learn - Intro to Deep Learning practice.
Single Neuron / Deep Neural Networks / SGD / Overfitting / Dropout+BatchNorm / Binary Classification.
Data: Red Wine Quality (regression on quality + binary good wine >=7)."""
import json, os
import pandas as pd
import numpy as np
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_absolute_error, accuracy_score

results = {"tensorflow_version": tf.__version__}
tf.random.set_seed(0)
np.random.seed(0)

data_path = None
for root, dirs, files in os.walk("/kaggle/input"):
    for f in files:
        if f.endswith(".csv"):
            p = os.path.join(root, f)
            try:
                head = pd.read_csv(p, nrows=2)
                if "quality" in head.columns:
                    data_path = p
                    break
            except Exception:
                pass
    if data_path:
        break
results["data_path"] = data_path
data = pd.read_csv(data_path)
results["shape"] = list(data.shape)

y_reg = data["quality"]
X = data.drop("quality", axis=1)
X_train, X_val, y_train, y_val = train_test_split(X, y_reg, test_size=0.2, random_state=0)
scaler = StandardScaler().fit(X_train)
Xtr = scaler.transform(X_train).astype("float32")
Xva = scaler.transform(X_val).astype("float32")
ytr = y_train.values.astype("float32")
yva = y_val.values.astype("float32")
input_shape = [Xtr.shape[1]]

def train_model(model, Xtr, ytr, Xva, yva, epochs=100, patience=10):
    model.compile(optimizer="adam", loss="mae", metrics=["mae"])
    early = keras.callbacks.EarlyStopping(patience=patience, restore_best_weights=True)
    hist = model.fit(Xtr, ytr, validation_data=(Xva, yva), epochs=epochs,
                     batch_size=256, callbacks=[early], verbose=0)
    pred = model.predict(Xva, verbose=0).flatten()
    return float(mean_absolute_error(yva, pred)), len(hist.history["loss"])

# Lesson 1: A single neuron (linear model)
m1 = keras.Sequential([layers.Input(shape=input_shape), layers.Dense(1)])
results["mae_single_neuron"], results["epochs_single_neuron"] = train_model(m1, Xtr, ytr, Xva, yva)

# Lesson 2: Deep neural network
m2 = keras.Sequential([
    layers.Input(shape=input_shape),
    layers.Dense(512, activation="relu"),
    layers.Dense(512, activation="relu"),
    layers.Dense(512, activation="relu"),
    layers.Dense(1),
])
results["mae_deep_network"], results["epochs_deep_network"] = train_model(m2, Xtr, ytr, Xva, yva)

# Lesson 3: SGD with different batch sizes (small vs large)
def sgd_model():
    return keras.Sequential([
        layers.Input(shape=input_shape),
        layers.Dense(256, activation="relu"),
        layers.Dense(256, activation="relu"),
        layers.Dense(1),
    ])
for bs in [16, 512]:
    m = sgd_model()
    m.compile(optimizer=keras.optimizers.SGD(learning_rate=0.01), loss="mae", metrics=["mae"])
    early = keras.callbacks.EarlyStopping(patience=10, restore_best_weights=True)
    hist = m.fit(Xtr, ytr, validation_data=(Xva, yva), epochs=100, batch_size=bs,
                 callbacks=[early], verbose=0)
    pred = m.predict(Xva, verbose=0).flatten()
    results[f"mae_sgd_batch_{bs}"] = float(mean_absolute_error(yva, pred))
    results[f"epochs_sgd_batch_{bs}"] = len(hist.history["loss"])

# Lesson 4+5: Overfitting control - dropout and batch normalization
m5 = keras.Sequential([
    layers.Input(shape=input_shape),
    layers.BatchNormalization(),
    layers.Dense(512, activation="relu"),
    layers.Dropout(0.3),
    layers.BatchNormalization(),
    layers.Dense(512, activation="relu"),
    layers.Dropout(0.3),
    layers.Dense(1),
])
results["mae_dropout_batchnorm"], results["epochs_dropout_batchnorm"] = train_model(m5, Xtr, ytr, Xva, yva)

# Lesson 6: Binary classification (good wine quality >= 7)
y_bin = (y_reg >= 7).astype(int)
results["good_wine_rate"] = float(y_bin.mean())
Xb_train, Xb_val, yb_train, yb_val = train_test_split(X, y_bin, test_size=0.2, random_state=0, stratify=y_bin)
scaler_b = StandardScaler().fit(Xb_train)
Xbtr = scaler_b.transform(Xb_train).astype("float32")
Xbva = scaler_b.transform(Xb_val).astype("float32")

mb = keras.Sequential([
    layers.Input(shape=input_shape),
    layers.Dense(256, activation="relu"),
    layers.Dropout(0.3),
    layers.Dense(256, activation="relu"),
    layers.Dropout(0.3),
    layers.Dense(1, activation="sigmoid"),
])
mb.compile(optimizer="adam", loss="binary_crossentropy", metrics=["accuracy"])
early = keras.callbacks.EarlyStopping(patience=10, restore_best_weights=True)
hist = mb.fit(Xbtr, yb_train.values.astype("float32"), validation_data=(Xbva, yb_val.values.astype("float32")),
              epochs=100, batch_size=256, callbacks=[early], verbose=0)
probs = mb.predict(Xbva, verbose=0).flatten()
results["binary_accuracy"] = float(accuracy_score(yb_val, (probs > 0.5).astype(int)))
results["binary_baseline_majority"] = float(max(yb_val.mean(), 1 - yb_val.mean()))
results["epochs_binary"] = len(hist.history["loss"])

with open("/kaggle/working/deep_learning_results.json", "w") as f:
    json.dump(results, f, ensure_ascii=False, indent=2)

print(json.dumps(results, ensure_ascii=False, indent=2))
