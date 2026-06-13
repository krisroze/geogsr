import os
import cv2
import numpy as np
import pandas as pd
import tensorflow as tf
from tensorflow.keras import layers, models
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsRegressor
import joblib

# --- CONFIG ---
KAGGLE_INPUT_DIR = "/kaggle/input/datasets/paulchambaz/google-street-view/dataset"
CSV_PATH = os.path.join(KAGGLE_INPUT_DIR, "coords.csv")
IMAGE_DIR = KAGGLE_INPUT_DIR
IMG_SIZE = (128, 128)
BATCH_SIZE = 32
MODEL_SAVE_PATH = "geogsr_cnn.keras"
KNN_SAVE_PATH = "geogsr_knn.pkl"
STATS_SAVE_PATH = "geogsr_stats.npz"


# --- DATA LOADING ---
df = pd.read_csv(CSV_PATH, header=None, names=["latitude", "longitude"])
df["image_path"] = df.index.map(lambda x: os.path.join(IMAGE_DIR, f"{x}.png"))

lat_min, lat_max = df["latitude"].min(), df["latitude"].max()
lon_min, lon_max = df["longitude"].min(), df["longitude"].max()

np.savez(STATS_SAVE_PATH, lat_min=lat_min, lat_max=lat_max, lon_min=lon_min, lon_max=lon_max)

train_df, val_df = train_test_split(df, test_size=0.20, random_state=42)


# --- DATA GENERATOR ---
class NormalizedGeoGenerator(tf.keras.utils.Sequence):
    def __init__(self, dataframe, batch_size=32, img_size=(128, 128), shuffle=True):
        self.dataframe = dataframe.reset_index(drop=True)
        self.batch_size = batch_size
        self.img_size = img_size
        self.shuffle = shuffle
        self.indexes = np.arange(len(self.dataframe))
        if self.shuffle:
            np.random.shuffle(self.indexes)

    def __len__(self):
        return int(np.ceil(len(self.dataframe) / self.batch_size))

    def on_epoch_end(self):
        if self.shuffle:
            np.random.shuffle(self.indexes)

    def __getitem__(self, index):
        batch_indexes = self.indexes[index * self.batch_size:(index + 1) * self.batch_size]
        X, y = [], []
        for idx in batch_indexes:
            row = self.dataframe.iloc[idx]
            if not os.path.exists(row["image_path"]):
                continue
            img = cv2.imread(row["image_path"])
            img = cv2.resize(img, self.img_size)
            img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
            X.append(img / 255.0)
            norm_lat = (row["latitude"] - lat_min) / (lat_max - lat_min)
            norm_lon = (row["longitude"] - lon_min) / (lon_max - lon_min)
            y.append([norm_lat, norm_lon])
        return np.array(X, dtype=np.float32), np.array(y, dtype=np.float32)


train_gen = NormalizedGeoGenerator(train_df, batch_size=BATCH_SIZE, img_size=IMG_SIZE, shuffle=True)
val_gen = NormalizedGeoGenerator(val_df, batch_size=BATCH_SIZE, img_size=IMG_SIZE, shuffle=False)


# --- CUSTOM METRIC ---
def denormalized_mae(y_true, y_pred):
    lat_true = y_true[:, 0] * (lat_max - lat_min) + lat_min
    lon_true = y_true[:, 1] * (lon_max - lon_min) + lon_min
    lat_pred = y_pred[:, 0] * (lat_max - lat_min) + lat_min
    lon_pred = y_pred[:, 1] * (lon_max - lon_min) + lon_min
    return tf.reduce_mean(tf.abs(lat_true - lat_pred) + tf.abs(lon_true - lon_pred)) / 2.0


# --- PHASE 1: TRAIN CNN HEAD (frozen base) ---
print("Phase 1: Training CNN with frozen MobileNetV2 base...")
base_model = tf.keras.applications.MobileNetV2(input_shape=(128, 128, 3), include_top=False, weights="imagenet")
base_model.trainable = False

model = models.Sequential([
    base_model,
    layers.GlobalAveragePooling2D(),
    layers.Dense(256, activation="relu"),
    layers.Dropout(0.3),
    layers.Dense(128, activation="relu"),
    layers.Dense(2, activation="sigmoid"),
])

model.compile(optimizer=tf.keras.optimizers.Adam(learning_rate=1e-3), loss="mse", metrics=[denormalized_mae])

model.fit(
    train_gen,
    validation_data=val_gen,
    epochs=30,
    callbacks=[
        tf.keras.callbacks.EarlyStopping(monitor="val_denormalized_mae", patience=5, restore_best_weights=True, mode="min")
    ],
)


# --- PHASE 2: FINE-TUNE (top 20 layers unfrozen) ---
print("Phase 2: Surgical fine-tuning on top MobileNetV2 block...")
for layer in base_model.layers[:-20]:
    layer.trainable = False
for layer in base_model.layers[-20:]:
    layer.trainable = True

model.compile(optimizer=tf.keras.optimizers.Adam(learning_rate=1e-6), loss="mse", metrics=[denormalized_mae])

model.fit(
    train_gen,
    validation_data=val_gen,
    epochs=10,
    callbacks=[
        tf.keras.callbacks.EarlyStopping(monitor="val_denormalized_mae", patience=3, restore_best_weights=True, mode="min")
    ],
)

model.save(MODEL_SAVE_PATH)
print(f"CNN saved to {MODEL_SAVE_PATH}")


# --- PHASE 3: TRAIN KNN ON COLOR HISTOGRAMS ---
print("Phase 3: Training KNN regressor on color histograms...")
X_train_hist, y_train_true = [], []

for _, row in train_df.iterrows():
    if not os.path.exists(row["image_path"]):
        continue
    img = cv2.imread(row["image_path"])
    img_res = cv2.resize(img, IMG_SIZE)
    hist = cv2.calcHist([img_res], [0, 1, 2], None, (12, 12, 12), [0, 256, 0, 256, 0, 256])
    cv2.normalize(hist, hist, norm_type=cv2.NORM_L2)
    X_train_hist.append(hist.flatten())
    y_train_true.append([row["latitude"], row["longitude"]])

X_train_hist = np.array(X_train_hist)
y_train_true = np.array(y_train_true)

knn_lat = KNeighborsRegressor(n_neighbors=7, weights="distance", metric="manhattan", n_jobs=-1)
knn_lon = KNeighborsRegressor(n_neighbors=7, weights="distance", metric="manhattan", n_jobs=-1)
knn_lat.fit(X_train_hist, y_train_true[:, 0])
knn_lon.fit(X_train_hist, y_train_true[:, 1])

joblib.dump({"knn_lat": knn_lat, "knn_lon": knn_lon}, KNN_SAVE_PATH)
print(f"KNN models saved to {KNN_SAVE_PATH}")


# --- PHASE 4: ENSEMBLE EVALUATION ---
print("Phase 4: Ensemble evaluation on validation set...")
X_val_hist, X_val_cnn, y_val_true = [], [], []

for _, row in val_df.iterrows():
    if not os.path.exists(row["image_path"]):
        continue
    img = cv2.imread(row["image_path"])
    img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    img_res = cv2.resize(img, IMG_SIZE)
    hist = cv2.calcHist([img_res], [0, 1, 2], None, (12, 12, 12), [0, 256, 0, 256, 0, 256])
    cv2.normalize(hist, hist, norm_type=cv2.NORM_L2)
    X_val_hist.append(hist.flatten())
    X_val_cnn.append(cv2.resize(img_rgb, IMG_SIZE) / 255.0)
    y_val_true.append([row["latitude"], row["longitude"]])

X_val_hist = np.array(X_val_hist)
X_val_cnn = np.array(X_val_cnn)
y_val_true = np.array(y_val_true)

pred_knn_lat = knn_lat.predict(X_val_hist)
pred_knn_lon = knn_lon.predict(X_val_hist)

pred_cnn_norm = model.predict(X_val_cnn, verbose=0)
pred_cnn_lat = pred_cnn_norm[:, 0] * (lat_max - lat_min) + lat_min
pred_cnn_lon = pred_cnn_norm[:, 1] * (lon_max - lon_min) + lon_min

final_lat = (pred_knn_lat + pred_cnn_lat) / 2.0
final_lon = (pred_knn_lon + pred_cnn_lon) / 2.0

mae_lat = np.mean(np.abs(y_val_true[:, 0] - final_lat))
mae_lon = np.mean(np.abs(y_val_true[:, 1] - final_lon))

print("=" * 60)
print("ENSEMBLE VALIDATION RESULTS")
print(f"  Latitude  MAE : {mae_lat:.4f} degrees")
print(f"  Longitude MAE : {mae_lon:.4f} degrees")
print(f"  Combined  MAE : {(mae_lat + mae_lon) / 2:.4f} degrees")
print("=" * 60)
