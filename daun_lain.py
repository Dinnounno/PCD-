import cv2
import numpy as np
import tensorflow as tf
from tensorflow.keras.models import load_model

# 1. Muat model klasifikasi .keras
print("Memuat model AI...")
model = load_model('model_daun_teh.keras')
print("Model berhasil dimuat!")

class_names = [
    '1. Tea algal leaf spot',
    '2. Brown Blight',
    '3. Gray Blight',
    '4. Helopeltis',
    '5. Red spider',
    '6. Green mirid bug',
    '7. Healthy leaf'
]

# 2. Buka kamera
cap = cv2.VideoCapture(0)

if not cap.isOpened():
    print("Error: Tidak dapat mengakses kamera.")
    exit()

print("\nKamera aktif! Arahkan daun teh ke depan kamera dengan latar belakang polos.")
print("Tekan tombol 'q' untuk keluar dari program.\n")

while True:
    ret, frame = cap.read()
    if not ret:
        break

    output_frame = frame.copy()
    
    # Deteksi kontur daun
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    blur = cv2.GaussianBlur(gray, (5, 5), 0)
    _, thresh = cv2.threshold(blur, 60, 255, cv2.THRESH_BINARY_INV)

    contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    label_text = "Mencari daun..."
    color_box = (0, 255, 255) # Kuning

    if contours:
        c = max(contours, key=cv2.contourArea)
        
        if cv2.contourArea(c) > 5000:
            x, y, w, h = cv2.boundingRect(c)
            cropped_leaf = frame[y:y+h, x:x+w]

            if cropped_leaf.size > 0:
                # --- PENINGKATAN KUALITAS GAMBAR (Pencerahan & Kontras) ---
                # Mengubah ke ruang warna LAB untuk meningkatkan kecerahan/kontras secara alami
                lab = cv2.cvtColor(cropped_leaf, cv2.COLOR_BGR2LAB)
                l, a, b = cv2.split(lab)
                clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
                cl = clahe.apply(l)
                limg = cv2.merge((cl, a, b))
                enhanced_leaf = cv2.cvtColor(limg, cv2.COLOR_LAB2BGR)
                # ---------------------------------------------------------

                # Pra-pemrosesan untuk MobileNetV2
                img_resized = cv2.resize(enhanced_leaf, (224, 224))
                img_array = np.array(img_resized, dtype=np.float32)
                img_array = np.expand_dims(img_array, axis=0)
                img_array = tf.keras.applications.mobilenet_v2.preprocess_input(img_array)

                # Prediksi
                predictions = model.predict(img_array, verbose=0)
                predicted_class_idx = np.argmax(predictions[0])
                confidence = np.max(predictions[0]) * 100

                class_name = class_names[predicted_class_idx]
                label_text = f"{class_name} ({confidence:.1f}%)"
                
                if "Healthy" in class_name:
                    color_box = (0, 255, 0) # Hijau
                else:
                    color_box = (0, 0, 255) # Merah

            # Gambar Bounding Box
            cv2.rectangle(output_frame, (x, y), (x + w, y + h), color_box, 2)
            cv2.putText(output_frame, label_text, (x, y - 10), 
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, color_box, 2)

    cv2.imshow('Deteksi Otomatis Daun Teh', output_frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()