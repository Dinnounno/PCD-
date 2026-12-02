"""
Deteksi penyakit/hama daun teh lewat webcam (OpenCV) - mode SCAN dengan SPASI.

Penggunaan:
    python deteksi_kamera_lokal.py              -> webcam (otomatis memilih kamera terakhir yang terdeteksi)
    python deteksi_kamera_lokal.py --cam 1      -> paksa memakai kamera nomor 1
    python deteksi_kamera_lokal.py foto.jpg     -> uji satu file gambar

Tombol:
    SPASI : scan (ambil gambar dan klasifikasi), hasil tampil di layar dan terminal
    c     : ganti ke kamera berikutnya (tekan terus sampai gambar webcam yang diinginkan muncul)
    l     : (opsional) hidupkan/matikan mode live
    + / - : perbesar / perkecil kotak hijau
    1 / 2 : pindai 1 daun atau 2 daun sekaligus (kotak kiri dan kanan, masing-masing punya hasil sendiri)
    m     : balik gambar kiri-kanan (menghilangkan / menampilkan efek cermin)
    q     : keluar

Letakkan di folder yang sama dengan model_daun_teh.keras.
Jalankan kalibrasi_model.py sekali agar model_config.json (urutan kelas + praproses) terbentuk.
"""
import os
import sys
import json
import re
import time
from collections import deque

import cv2
import numpy as np
import tensorflow as tf
from tensorflow.keras.models import load_model

# ================== PENGATURAN ==================
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(BASE_DIR, "model_daun_teh.keras")
CONFIG_PATH = os.path.join(BASE_DIR, "model_config.json")
CLASS_JSON = os.path.join(BASE_DIR, "class_names.json")

THRESHOLD = 0.60          # di bawah ini ditampilkan sebagai "TIDAK YAKIN"
CAMERA_INDEX = None       # None = otomatis (kamera terakhir yang terdeteksi, biasanya webcam eksternal)
                          # atau isi angka, misalnya 1
MAX_CAMERA_INDEX = 5      # periksa kamera nomor 0 sampai angka ini
USE_ROI = True            # True: pindai hanya isi kotak hijau | False: pindai seluruh layar (seperti versi awal)
ROI_FRAC = 0.65           # ukuran kotak hijau (porsi sisi terpendek layar)
FLIP_HORIZONTAL = True   # True: balik gambar kiri-kanan (menghilangkan efek cermin); bisa diganti dengan tombol m
NUM_ZONES = 1          # jumlah daun yang dipindai sekaligus: 1 atau 2 (bisa diganti saat berjalan dengan tombol 1 / 2)
START_LIVE = False        # False = scan manual dengan SPASI
PREDICT_INTERVAL = 0.25   # detik antar prediksi pada mode live
SMOOTH_N = 4              # rata-rata prediksi pada mode live
# =================================================

print("Memuat model AI...")
model = load_model(MODEL_PATH)
print("Model berhasil dimuat!")
IMG_SIZE = tuple(model.input_shape[1:3])
N_OUT = int(model.output_shape[-1])


def has_internal_norm(m):
    for layer in m.layers:
        if isinstance(layer, tf.keras.layers.Rescaling):
            return True
        if "rescal" in layer.name.lower() or "preprocess" in layer.name.lower():
            return True
        if isinstance(layer, tf.keras.Model) and has_internal_norm(layer):
            return True
    return False


# ---------- konfigurasi: nama kelas + cara praproses ----------
CALIBRATED = os.path.exists(CONFIG_PATH)
USE_BGR = False
if os.path.exists(CONFIG_PATH):
    with open(CONFIG_PATH, encoding="utf-8") as f:
        cfg = json.load(f)
    class_names = cfg["class_names"]
    PREPROCESS = cfg["preprocess"]
    USE_BGR = bool(cfg.get("use_bgr", False))
    print("Konfigurasi dimuat dari model_config.json")
else:
    if os.path.exists(CLASS_JSON):
        with open(CLASS_JSON, encoding="utf-8") as f:
            class_names = json.load(f)
        print("Nama kelas dimuat dari class_names.json")
    else:
        class_names = ["1. Tea algal leaf spot", "2. Brown Blight", "3. Gray Blight", "4. Helopeltis",
                       "5. Red spider", "6. Green mirid bug", "7. Healthy leaf"]
        print("PERINGATAN: model_config.json / class_names.json tidak ditemukan.")
        print("            Memakai urutan nomor folder dataset (1-7), BELUM TENTU BENAR.")
        print("            Jalankan: python kalibrasi_model.py \"folder\\dataset\"")
    PREPROCESS = "raw" if has_internal_norm(model) else "mobilenet_v2"

if len(class_names) != N_OUT:
    raise ValueError(f"Jumlah kelas ({len(class_names)}) != output model ({N_OUT}).")
class_names = [re.sub(r"^\d+\.\s*", "", n) for n in class_names]   # buang awalan nomor "1. " untuk tampilan
print("Praproses:", PREPROCESS, "| kanal:", "BGR" if USE_BGR else "RGB", "| ukuran input:", IMG_SIZE)


def apply_mode(x, mode):
    if mode == "mobilenet_v2":
        return x / 127.5 - 1.0
    if mode == "div255":
        return x / 255.0
    return x


def preprocess(img_bgr):
    img = cv2.resize(img_bgr, IMG_SIZE, interpolation=cv2.INTER_AREA)
    if not USE_BGR:
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)   # OpenCV BGR -> RGB (sesuai training)
    return np.expand_dims(apply_mode(img.astype("float32"), PREPROCESS), axis=0)


def infer(img_bgr):
    return np.asarray(model(preprocess(img_bgr), training=False))[0]


def print_detail(probs, title=None):
    i = int(np.argmax(probs))
    conf = float(probs[i])
    name = class_names[i] if conf >= THRESHOLD else "TIDAK YAKIN"
    print("=" * 44)
    if title:
        print(title)
        print("-" * 44)
    print(f"HASIL PREDIKSI    : {name}")
    print(f"TINGKAT KEYAKINAN : {conf * 100:.2f}%")
    print("-" * 44)
    for k in np.argsort(probs)[::-1]:
        print(f"  {class_names[k]:22s} {probs[k] * 100:6.2f}%")
    print("=" * 44 + "\n")


# ---------- baca argumen ----------
args = sys.argv[1:]
cam_arg = None
if "--cam" in args:
    k = args.index("--cam")
    try:
        cam_arg = int(args[k + 1])
    except (IndexError, ValueError):
        print("Pemakaian: --cam <nomor>, contoh: python deteksi_kamera_lokal.py --cam 1")
        sys.exit(1)
    del args[k:k + 2]

# ---------- mode uji satu gambar ----------
if args:
    img = cv2.imdecode(np.fromfile(args[0], dtype=np.uint8), cv2.IMREAD_COLOR)
    if img is None:
        raise FileNotFoundError(f"Tidak bisa membaca gambar: {args[0]}")
    print_detail(infer(img))
    sys.exit(0)


# ---------- fungsi kamera ----------
def open_camera(index):
    """Buka kamera dengan beberapa backend Windows; hanya berhasil jika frame benar-benar terbaca."""
    backends = [cv2.CAP_DSHOW, cv2.CAP_MSMF, cv2.CAP_ANY] if os.name == "nt" else [cv2.CAP_ANY]
    for backend in backends:
        cap = cv2.VideoCapture(index, backend)
        if cap.isOpened():
            ok = False
            for _ in range(5):                 # beberapa frame pertama kadang kosong
                ok, _frame = cap.read()
                if ok:
                    break
            if ok:
                return cap
        cap.release()
    return None


def list_cameras(max_index):
    found = []
    for i in range(max_index + 1):
        cap = open_camera(i)
        if cap is not None:
            w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
            h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
            print(f"  kamera {i}: terbaca ({w}x{h})")
            found.append(i)
            cap.release()
    return found


def get_zones(frame, n, frac):
    """Daftar kotak (x0, y0, lebar, tinggi). n = jumlah daun yang dipindai sekaligus (berdampingan)."""
    h, w = frame.shape[:2]
    if not USE_ROI:
        return [(k * w // n, 0, w // n, h) for k in range(n)]
    s = int(min(h, w / n) * frac)
    zones = []
    for k in range(n):
        cx = int(w * (k + 0.5) / n)
        zones.append((cx - s // 2, (h - s) // 2, s, s))
    return zones


def draw_text(img, text, org, scale, color, thick=2):
    cv2.putText(img, text, org, cv2.FONT_HERSHEY_SIMPLEX, scale, (0, 0, 0), thick + 2, cv2.LINE_AA)
    cv2.putText(img, text, org, cv2.FONT_HERSHEY_SIMPLEX, scale, color, thick, cv2.LINE_AA)


# ---------- pilih dan buka kamera ----------
print("\nMencari kamera yang tersedia...")
found = list_cameras(MAX_CAMERA_INDEX)
if not found and cam_arg is None and CAMERA_INDEX is None:
    print("Tidak ada kamera yang bisa dibuka.")
    print("Cek: webcam tercolok dan terdeteksi Windows, tidak sedang dipakai aplikasi lain (Zoom, Teams, Camera),")
    print("     dan izin kamera untuk aplikasi desktop aktif (Settings > Privacy & security > Camera).")
    sys.exit(1)

if cam_arg is not None:
    cam_index = cam_arg
elif CAMERA_INDEX is not None:
    cam_index = CAMERA_INDEX
else:
    cam_index = found[-1]

cap = open_camera(cam_index)
if cap is None:
    print(f"Kamera {cam_index} tidak bisa dibuka. Kamera yang terdeteksi: {found}")
    sys.exit(1)
if cam_index not in found:
    found.append(cam_index)
    found.sort()
print(f"\nMemakai kamera nomor {cam_index}. Tekan 'c' untuk ganti kamera jika yang tampil bukan webcam eksternal.")
print("Letakkan SATU daun memenuhi kotak hijau, cukup terang, lalu tekan SPASI untuk scan.")
print("SPASI = scan | c = ganti kamera | 1/2 = jumlah daun | m = balik kiri-kanan | l = live on/off | + / - = ukuran kotak | q = keluar\n")

live = START_LIVE
flip_h = FLIP_HORIZONTAL
roi_frac = ROI_FRAC
n_zones = NUM_ZONES
last_t = 0.0


def reset_state(n):
    return [None] * n, [deque(maxlen=SMOOTH_N) for _ in range(n)]


results, histories = reset_state(n_zones)

while True:
    ret, frame = cap.read()
    if not ret:
        print("Gagal membaca frame dari kamera.")
        break

    if flip_h:
        frame = cv2.flip(frame, 1)   # balik kiri-kanan, teks overlay tetap terbaca normal

    zones = get_zones(frame, n_zones, roi_frac)
    rois = [frame[y0:y0 + rh, x0:x0 + rw] for (x0, y0, rw, rh) in zones]

    if live and time.time() - last_t >= PREDICT_INTERVAL:
        for k, roi in enumerate(rois):
            histories[k].append(infer(roi))
            results[k] = np.mean(histories[k], axis=0)
        last_t = time.time()

    # ---------- gambar tampilan ----------
    display = frame.copy()
    for k, (x0, y0, rw, rh) in enumerate(zones):
        probs = results[k]
        if probs is None:
            color = (255, 255, 255)
            line1 = f"Kotak {k + 1}" if n_zones > 1 else "Tekan SPASI untuk scan"
            line2 = ""
        else:
            i = int(np.argmax(probs))
            conf = float(probs[i])
            if conf >= THRESHOLD:
                color = (0, 200, 0)
                line1 = class_names[i]
                line2 = f"{conf * 100:.0f}%"
            else:
                color = (0, 165, 255)
                line1 = "TIDAK YAKIN"
                line2 = f"{class_names[i]}? {conf * 100:.0f}%"
        if USE_ROI or n_zones > 1:
            cv2.rectangle(display, (x0, y0), (x0 + rw, y0 + rh), color, 2)
        ty = y0 - 34 if y0 >= 50 else y0 + 24
        draw_text(display, line1, (x0 + 4, ty), 0.6, color)
        if line2:
            draw_text(display, line2, (x0 + 4, ty + 26), 0.6, color, 2)

    if not CALIBRATED:
        draw_text(display, "BELUM DIKALIBRASI: urutan kelas bisa salah", (10, display.shape[0] - 14), 0.6, (0, 0, 255), 2)
    cv2.imshow("Deteksi Penyakit Daun Teh", display)

    # ---------- tombol ----------
    key = cv2.waitKey(1) & 0xFF
    if key == ord(" "):
        print("Mengambil gambar dan memproses...")
        for k, roi in enumerate(rois):
            probs = infer(roi)
            histories[k].clear()
            histories[k].append(probs)
            results[k] = probs
            print_detail(probs, f"KOTAK {k + 1}" if n_zones > 1 else None)
    elif key == ord("c"):
        if len(found) < 2:
            print("Hanya 1 kamera yang terdeteksi.")
        else:
            nxt = found[(found.index(cam_index) + 1) % len(found)]
            new_cap = open_camera(nxt)
            if new_cap is None:
                print(f"Kamera {nxt} tidak bisa dibuka.")
            else:
                cap.release()
                cap = new_cap
                cam_index = nxt
                results, histories = reset_state(n_zones)
                print(f"Beralih ke kamera nomor {cam_index}")
    elif key in (ord("1"), ord("2")):
        new_n = int(chr(key))
        if new_n != n_zones:
            n_zones = new_n
            results, histories = reset_state(n_zones)
            print(f"Jumlah daun yang dipindai: {n_zones}")
    elif key == ord("m"):
        flip_h = not flip_h
        print("Balik kiri-kanan:", "aktif" if flip_h else "mati")
    elif key == ord("l"):
        live = not live
        results, histories = reset_state(n_zones)
    elif key in (ord("+"), ord("=")):
        roi_frac = min(1.0, roi_frac + 0.05)
    elif key == ord("-"):
        roi_frac = max(0.2, roi_frac - 0.05)
    elif key == ord("q"):
        break

cap.release()
cv2.destroyAllWindows()