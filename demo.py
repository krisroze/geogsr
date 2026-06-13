import os
import cv2
import numpy as np
import requests
import joblib
import tensorflow as tf
import matplotlib.pyplot as plt
from io import BytesIO
from PIL import Image

# --- CONFIG ---
BASE_DIR    = os.path.dirname(__file__)
MODEL_PATH  = os.path.join(BASE_DIR, "models", "geogsr_cnn.keras")
KNN_PATH    = os.path.join(BASE_DIR, "models", "geogsr_knn.pkl")
STATS_PATH  = os.path.join(BASE_DIR, "models", "geogsr_stats.npz")
IMG_SIZE    = (128, 128)
GSV_API_KEY = os.environ.get("GSV_API_KEY", "")  # set in .env or export before running

# Real-world demo locations: (label, latitude, longitude)
DEMO_LOCATIONS = [
    ("Eiffel Tower, Paris",        48.8584,   2.2945),
    ("Times Square, New York",     40.7580,  -73.9855),
    ("Shibuya Crossing, Tokyo",    35.6595,  139.7004),
    ("Sydney Opera House",        -33.8568,  151.2153),
    ("Colosseum, Rome",            41.8902,   12.4922),
]


# --- LOAD MODELS AND STATS ---
def load_assets():
    stats = np.load(STATS_PATH)
    lat_min, lat_max = float(stats["lat_min"]), float(stats["lat_max"])
    lon_min, lon_max = float(stats["lon_min"]), float(stats["lon_max"])

    def denormalized_mae(y_true, y_pred):
        lat_true = y_true[:, 0] * (lat_max - lat_min) + lat_min
        lon_true = y_true[:, 1] * (lon_max - lon_min) + lon_min
        lat_pred = y_pred[:, 0] * (lat_max - lat_min) + lat_min
        lon_pred = y_pred[:, 1] * (lon_max - lon_min) + lon_min
        return tf.reduce_mean(tf.abs(lat_true - lat_pred) + tf.abs(lon_true - lon_pred)) / 2.0

    cnn = tf.keras.models.load_model(MODEL_PATH, custom_objects={"denormalized_mae": denormalized_mae})
    knn_bundle = joblib.load(KNN_PATH)
    return cnn, knn_bundle["knn_lat"], knn_bundle["knn_lon"], lat_min, lat_max, lon_min, lon_max


# --- FETCH STREET VIEW IMAGE ---
def fetch_gsv_image(lat, lon, size="640x400", fov=90, heading=0, pitch=0):
    if not GSV_API_KEY:
        raise RuntimeError("GSV_API_KEY is not set. Export it or add it to a .env file.")
    url = (
        f"https://maps.googleapis.com/maps/api/streetview"
        f"?size={size}&location={lat},{lon}"
        f"&fov={fov}&heading={heading}&pitch={pitch}&key={GSV_API_KEY}"
    )
    resp = requests.get(url, timeout=10)
    resp.raise_for_status()
    return np.array(Image.open(BytesIO(resp.content)).convert("RGB"))


# --- ENSEMBLE PREDICT ---
def predict(img_rgb, cnn, knn_lat, knn_lon, lat_min, lat_max, lon_min, lon_max):
    # CNN branch
    img_cnn = cv2.resize(img_rgb, IMG_SIZE) / 255.0
    pred_norm = cnn.predict(np.expand_dims(img_cnn, axis=0), verbose=0)[0]
    pred_cnn_lat = pred_norm[0] * (lat_max - lat_min) + lat_min
    pred_cnn_lon = pred_norm[1] * (lon_max - lon_min) + lon_min

    # KNN branch (color histogram)
    img_bgr = cv2.resize(cv2.cvtColor(img_rgb, cv2.COLOR_RGB2BGR), IMG_SIZE)
    hist = cv2.calcHist([img_bgr], [0, 1, 2], None, (12, 12, 12), [0, 256, 0, 256, 0, 256])
    cv2.normalize(hist, hist, norm_type=cv2.NORM_L2)
    feat = hist.flatten().reshape(1, -1)
    pred_knn_lat = knn_lat.predict(feat)[0]
    pred_knn_lon = knn_lon.predict(feat)[0]

    # Equal-weight ensemble
    final_lat = (pred_cnn_lat + pred_knn_lat) / 2.0
    final_lon = (pred_cnn_lon + pred_knn_lon) / 2.0
    return final_lat, final_lon, pred_cnn_lat, pred_cnn_lon, pred_knn_lat, pred_knn_lon


# --- DEMO RUNNER ---
def run_demo():
    print("Loading models...")
    cnn, knn_lat, knn_lon, lat_min, lat_max, lon_min, lon_max = load_assets()

    n = len(DEMO_LOCATIONS)
    fig, axes = plt.subplots(n, 2, figsize=(14, n * 4))
    fig.suptitle("GeoGSR: Street View Geolocation Demo", fontsize=16, fontweight="bold")

    for i, (label, true_lat, true_lon) in enumerate(DEMO_LOCATIONS):
        print(f"[{i+1}/{n}] {label}")
        try:
            img_rgb = fetch_gsv_image(true_lat, true_lon)
        except Exception as e:
            print(f"  Skipped — {e}")
            continue

        final_lat, final_lon, cnn_lat, cnn_lon, knn_lat_p, knn_lon_p = predict(
            img_rgb, cnn, knn_lat, knn_lon, lat_min, lat_max, lon_min, lon_max
        )
        err_lat = abs(true_lat - final_lat)
        err_lon = abs(true_lon - final_lon)

        # Left panel: street view image
        axes[i][0].imshow(img_rgb)
        axes[i][0].set_title(label, fontsize=11, fontweight="bold")
        axes[i][0].axis("off")

        # Right panel: prediction breakdown
        ax = axes[i][1]
        ax.axis("off")
        rows = [
            ("True Location",    f"Lat {true_lat:+.4f}   Lon {true_lon:+.4f}", "#2ecc71"),
            ("CNN Prediction",   f"Lat {cnn_lat:+.4f}   Lon {cnn_lon:+.4f}",   "#3498db"),
            ("KNN Prediction",   f"Lat {knn_lat_p:+.4f}   Lon {knn_lon_p:+.4f}", "#9b59b6"),
            ("Ensemble (final)", f"Lat {final_lat:+.4f}   Lon {final_lon:+.4f}", "#e67e22"),
            ("Error",            f"ΔLat {err_lat:.4f}°   ΔLon {err_lon:.4f}°",  "#e74c3c"),
        ]
        for j, (title, value, color) in enumerate(rows):
            y = 0.85 - j * 0.18
            ax.text(0.02, y,        title, transform=ax.transAxes, fontsize=10, fontweight="bold", color=color)
            ax.text(0.02, y - 0.07, value, transform=ax.transAxes, fontsize=10, family="monospace", color="#333333")

        print(f"  True:     ({true_lat:+.4f}, {true_lon:+.4f})")
        print(f"  Ensemble: ({final_lat:+.4f}, {final_lon:+.4f})  ΔLat={err_lat:.4f}° ΔLon={err_lon:.4f}°\n")

    out_path = os.path.join(BASE_DIR, "demo_results.png")
    plt.tight_layout()
    plt.savefig(out_path, dpi=120, bbox_inches="tight")
    plt.show()
    print(f"Results saved to {out_path}")


if __name__ == "__main__":
    run_demo()
