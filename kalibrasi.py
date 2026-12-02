"""
Kalibrasi model: mencari URUTAN KELAS dan CARA PRAPROSES yang benar untuk model_daun_teh.keras.

Cara pakai (di folder yang sama dengan model_daun_teh.keras):
    python kalibrasi_model.py "C:\\path\\ke\\folder\\dataset"
    (atau jalankan tanpa argumen, lalu tempel path dataset saat diminta)

Skrip menguji model dengan beberapa gambar dari tiap folder kelas dataset, mencoba beberapa
cara praproses, lalu menyimpan hasil terbaik ke model_config.json (dibaca otomatis oleh
deteksi_kamera_lokal.py).
"""
import os
import sys
import json
import random
from itertools import permutations

import cv2
import numpy as np
from tensorflow.keras.models import load_model

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(BASE_DIR, "model_daun_teh.keras")
CONFIG_PATH = os.path.join(BASE_DIR, "model_config.json")
N_PER_CLASS = 40
IMG_EXT = (".jpg", ".jpeg", ".png")

# Path folder dataset: bisa diisi di sini, lewat argumen terminal, atau diketik saat skrip berjalan.
DEFAULT_DATASET_DIR = ""     # contoh: r"C:\Users\nama\Downloads\archive"

if len(sys.argv) > 1:
    DATASET_DIR = sys.argv[1]
elif DEFAULT_DATASET_DIR:
    DATASET_DIR = DEFAULT_DATASET_DIR
else:
    DATASET_DIR = input("Tempel path folder dataset (folder yang berisi folder-folder kelas): ").strip().strip('"')

if not os.path.isdir(DATASET_DIR):
    print(f"Folder tidak ditemukan: {DATASET_DIR}")
    print("Jika dataset masih berupa .zip, ekstrak dulu, lalu isi path folder hasil ekstraknya.")
    sys.exit(1)


def clean_dirs(path):
    return [d for d in sorted(os.listdir(path))
            if os.path.isdir(os.path.join(path, d)) and not d.startswith(("_", "."))]


def find_root(path):
    while True:
        subdirs = clean_dirs(path)
        has_images = any(f.lower().endswith(IMG_EXT) for f in os.listdir(path))
        if len(subdirs) == 1 and not has_images:
            path = os.path.join(path, subdirs[0])
        else:
            return path


def best_assignment(cm):
    """Pasangan folder -> indeks output yang 1-ke-1 dan memberi jumlah tebakan benar terbanyak."""
    n = cm.shape[0]
    if n <= 8:
        best, best_perm = -1, None
        for perm in permutations(range(n)):
            sc = sum(int(cm[i, perm[i]]) for i in range(n))
            if sc > best:
                best, best_perm = sc, perm
        return list(best_perm), best
    pairs = sorted(((int(cm[i, j]), i, j) for i in range(n) for j in range(n)), reverse=True)
    used_r, used_c, perm, total = set(), set(), [None] * n, 0
    for cnt, i, j in pairs:
        if i not in used_r and j not in used_c:
            perm[i] = j; used_r.add(i); used_c.add(j); total += cnt
    return perm, total


def apply_mode(x, mode):
    if mode == "mobilenet_v2":
        return x / 127.5 - 1.0
    if mode == "div255":
        return x / 255.0
    return x   # "raw": 0-255 apa adanya (normalisasi ada di dalam model)


print("Memuat model...")
model = load_model(MODEL_PATH)
IMG_SIZE = tuple(model.input_shape[1:3])
n_out = int(model.output_shape[-1])

root = find_root(DATASET_DIR)
folders = clean_dirs(root)
print("Folder dataset :", root)
print("Folder kelas   :", folders)
if len(folders) != n_out:
    print(f"\nJumlah folder kelas ({len(folders)}) tidak sama dengan output model ({n_out}).")
    print("Arahkan ke folder yang langsung berisi folder-folder kelas.")
    sys.exit(1)

# ---------- ambil sampel gambar ----------
random.seed(42)
images, y_true = [], []
for i, name in enumerate(folders):
    files = []
    for r, _, fs in os.walk(os.path.join(root, name)):
        files += [os.path.join(r, f) for f in fs if f.lower().endswith(IMG_EXT)]
    random.shuffle(files)
    for p in files[:N_PER_CLASS]:
        img = cv2.imdecode(np.fromfile(p, dtype=np.uint8), cv2.IMREAD_COLOR)   # BGR
        if img is None:
            continue
        images.append(cv2.resize(img, IMG_SIZE, interpolation=cv2.INTER_AREA))
        y_true.append(i)

X_bgr = np.stack(images).astype("float32")
y_true = np.array(y_true)
print(f"Sampel uji     : {len(y_true)} gambar ({N_PER_CLASS} per kelas)\n")

# ---------- coba semua kombinasi praproses ----------
results = []
for use_bgr in (False, True):
    X = X_bgr if use_bgr else np.ascontiguousarray(X_bgr[..., ::-1])   # RGB atau BGR
    for mode in ("raw", "mobilenet_v2", "div255"):
        probs = model.predict(apply_mode(X, mode), batch_size=32, verbose=0)
        pred = probs.argmax(axis=1)
        cm = np.zeros((n_out, n_out), dtype=int)
        for t, p in zip(y_true, pred):
            cm[t, p] += 1
        perm, correct = best_assignment(cm)
        results.append({
            "mode": mode,
            "use_bgr": use_bgr,
            "cm": cm,
            "perm": perm,
            "acc": correct / cm.sum(),                 # akurasi dengan pasangan kelas 1-ke-1 terbaik
            "acc_abjad": np.trace(cm) / cm.sum(),      # jika urutan kelas = urutan nama folder
        })

results.sort(key=lambda r: r["acc"], reverse=True)

print(f"{'praproses':14s} {'kanal':6s} {'akurasi':>9s} {'akurasi urutan folder':>23s}")
for r in results:
    print(f"{r['mode']:14s} {'BGR' if r['use_bgr'] else 'RGB':6s} {r['acc']*100:8.1f}% {r['acc_abjad']*100:22.1f}%")
print(f"(tebakan acak untuk {n_out} kelas = {100 / n_out:.1f}%)")

best = results[0]
perm = best["perm"]
cm = best["cm"]
print("\nKombinasi terbaik:", best["mode"], "|", "BGR" if best["use_bgr"] else "RGB",
      f"| akurasi {best['acc']*100:.1f}%")

names = [None] * n_out
for i, name in enumerate(folders):
    names[perm[i]] = name

print("\nPemetaan folder -> indeks output model, dan seberapa sering tiap kelas dikenali:")
for i, name in enumerate(folders):
    idx = perm[i]
    row = cm[i]
    total_i = max(int(row.sum()), 1)
    others = [(int(row[j]), j) for j in range(n_out) if j != idx and row[j] > 0]
    extra = ""
    if others:
        cnt, j = max(others)
        extra = f" | paling sering tertukar dengan: {names[j]} ({cnt / total_i * 100:.0f}%)"
    print(f"  {name:25s} -> indeks {idx}  dikenali {row[idx] / total_i * 100:5.1f}%{extra}")

print("\nCatatan: sampel diambil dari seluruh dataset (termasuk gambar yang dipakai saat training),")
print("jadi akurasi sebenarnya pada foto baru biasanya lebih rendah dari angka di atas.")

if best["acc"] < 0.60:
    print("\nPERINGATAN: akurasi di bawah 60%. Model tidak cocok dengan dataset ini atau belum belajar baik.")
    print("model_config.json TIDAK ditulis. Latih ulang model dengan notebook training.")
    sys.exit(2)

config = {"class_names": names, "preprocess": best["mode"], "use_bgr": bool(best["use_bgr"])}
with open(CONFIG_PATH, "w", encoding="utf-8") as f:
    json.dump(config, f, ensure_ascii=False, indent=2)

print("\nUrutan kelas model :", names)
print("Sama dengan urutan folder? :", "ya" if perm == list(range(n_out)) else "TIDAK")
print("Konfigurasi disimpan ke:", CONFIG_PATH)