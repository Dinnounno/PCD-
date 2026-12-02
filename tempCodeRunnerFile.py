import streamlit as st
import tensorflow as tf
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing import image
import numpy as np
from PIL import Image
from streamlit_webrtc import webrtc_streamer, WebRtcMode
import av

# 1. Konfigurasi Halaman Web
st.set_page_config(page_title="Pendeteksi Daun Teh - Webcam Eksternal", page_icon="🌱", layout="centered")

st.title("🌱 Deteksi Penyakit Daun Teh (Webcam Eksternal)")
st.write("Gunakan kamera eksternal atau webcam pilihan Anda untuk mendeteksi penyakit daun teh secara langsung.")

# 2. Load Model (.keras)
@st.cache_resource
def load_my_model():
    model = load_model('model_daun_teh.keras')
    return model

with st.spinner("Memuat model AI..."):
    model = load_my_model()

# Daftar kelas penyakit daun teh
class_names = [
    '1. Tea algal leaf spot',
    '2. Brown Blight',
    '3. Gray Blight',
    '4. Helopeltis',
    '5. Red spider',
    '6. Green mirid bug',
    '7. Healthy leaf'
]

# Variabel penampung frame gambar dari video stream
captured_image = None

# 3. Fungsi untuk menangkap frame video secara real-time
def video_frame_callback(frame: av.VideoFrame) -> av.VideoFrame:
    global captured_image
    img = frame.to_ndarray(format="bgr24") # Ubah ke format numpy array OpenCV
    captured_image = img.copy() # Simpan frame saat ini
    return frame

# 4. Inisialisasi komponen WebRTC dengan fitur pemilihan perangkat (Media Devices)
webrtc_ctx = webrtc_streamer(
    key="tea-leaf-camera",
    mode=WebRtcMode.SENDRECV,
    rtc_configuration={"iceServers": [{"urls": ["stun:stun.l.google.com:19302"]}]},
    video_frame_callback=video_frame_callback,
    media_stream_constraints={"video": True, "audio": False},
    async_processing=True,
)

st.markdown("---")

# 5. Tombol untuk melakukan snapshot/capture dari video streaming yang aktif
if webrtc_ctx.state.playing:
    if st.button("📸 Ambil Foto dan Analisis"):
        if captured_image is not None:
            # Konversi dari BGR (OpenCV) ke RGB (PIL Image)
            rgb_image = cv2_cvtColor_rgb = cv2_convert(captured_image) # atau konversi manual numpy
            
            # Konversi menggunakan PIL
            img_pil = Image.fromarray(cv2.cvtColor(captured_image, cv2.COLOR_BGR2RGB))
            
            st.image(img_pil, caption="Foto Daun yang Diambil dari Kamera", use_column_width=True)
            
            with st.spinner("Sedang menganalisis..."):
                # Pra-pemrosesan gambar
                img_resized = img_pil.resize((224, 224))
                img_array = image.img_to_array(img_resized)
                img_array = np.expand_dims(img_array, axis=0)
                img_array = tf.keras.applications.mobilenet_v2.preprocess_input(img_array)

                # Prediksi model
                predictions = model.predict(img_array)
                predicted_class_idx = np.argmax(predictions[0])
                confidence = np.max(predictions[0]) * 100

                # Tampilkan Hasil
                st.subheader("Hasil Analisis:")
                st.success(f"**Jenis Kondisi/Penyakit:** {class_names[predicted_class_idx]}")
                st.info(f"**Tingkat Keyakinan (Confidence):** {confidence:.2f}%")
        else:
            st.warning("Belum ada frame video yang tertangkap. Pastikan kamera menyala.")
else:
    st.info("👆 Klik tombol **'START'** di atas untuk menyalakan kamera. Anda dapat memilih webcam eksternal melalui ikon pengaturan (setting) pada pemutar video jika terdeteksi lebih dari satu kamera.")