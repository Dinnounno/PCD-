// Kamus informasi agronomi sesuai 7 label kelas model Anda
const DISEASE_INFO = {
  "1. Tea algal leaf spot": {
    title: "1. Tea Algal Leaf Spot (Bercak Alga)",
    scientific: "Cephaleuros virescens — Infeksi alga parasitik",
    severity: "Perlu Penanganan",
    stateClass: "state-warning",
    advice: "Pangkas ranting yang terlalu rimbun untuk mengurangi kelembapan kebun dan aplikasikan fungisida berbahan aktif tembaga."
  },
  "2. Brown Blight": {
    title: "2. Brown Blight (Hawar Cokelat)",
    scientific: "Colletotrichum camelliae — Infeksi jamur",
    severity: "Infeksi Tinggi",
    stateClass: "state-danger",
    advice: "Segera petik dan musnahkan daun terinfeksi agar spora tidak menyebar, lalu semprotkan fungisida mankozeb atau karbendazim sesuai dosis."
  },
  "3. Gray Blight": {
    title: "3. Gray Blight (Hawar Kelabu)",
    scientific: "Pestalotiopsis theae — Nekrosis tepi daun",
    severity: "Infeksi Tinggi",
    stateClass: "state-danger",
    advice: "Hindari pelukaan daun saat pemetikan, kurangi naungan berlebih, dan lakukan penyemprotan fungisida kontak secara berkala."
  },
  "4. Helopeltis": {
    title: "4. Serangan Hama Helopeltis",
    scientific: "Helopeltis spp. — Hama pengisap pucuk daun",
    severity: "Infeksi Tinggi",
    stateClass: "state-danger",
    advice: "Lakukan pemetikan pucuk secara teratur (daur petik pendek), bersihkan gulma inang, dan kendalikan dengan insektisida nabati atau sesuai anjuran PHT."
  },
  "5. Red spider": {
    title: "5. Serangan Tungau Merah (Red Spider)",
    scientific: "Oligonychus coffeae — Hama tungau daun",
    severity: "Perlu Penanganan",
    stateClass: "state-warning",
    advice: "Jaga kelembapan mikro kebun, pangkas daun tua yang terserang berat, dan gunakan akarisida selektif bila populasi melewati ambang kendali."
  },
  "6. Green mirid bug": {
    title: "6. Serangan Kepik Hijau (Green Mirid Bug)",
    scientific: "Creontiades / Helopeltis mirid — Hama pengisap cairan daun",
    severity: "Perlu Penanganan",
    stateClass: "state-warning",
    advice: "Lakukan monitoring rutin pada tunas muda, pertahankan musuh alami di kebun, dan aplikasikan pengendalian terpadu bila kerusakan pucuk meluas."
  },
  "7. Healthy leaf": {
    title: "7. Daun Sehat (Healthy Leaf)",
    scientific: "Camellia sinensis — Jaringan klorofil normal",
    severity: "Kondisi Optimal",
    stateClass: "state-healthy",
    advice: "Daun teh dalam kondisi sehat tanpa infeksi patogen maupun serangan hama. Pertahankan interval pemetikan pucuk (7–10 hari) dan pemupukan berimbang NPK."
  }
};

// Referensi Elemen DOM
const wsStatus = document.getElementById("wsStatus");
const wsStatusText = document.getElementById("wsStatusText");

// Navigasi Halaman
const tabScan = document.getElementById("tabScan");
const tabHistory = document.getElementById("tabHistory");
const pageScan = document.getElementById("pageScan");
const pageHistory = document.getElementById("pageHistory");
const historyBadge = document.getElementById("historyBadge");

// Elemen Kamera & Input
const fileInput = document.getElementById("fileInput");
const btnToggleCam = document.getElementById("btnToggleCam");
const btnCaptureCam = document.getElementById("btnCaptureCam");
const previewImage = document.getElementById("previewImage");
const webcamVideo = document.getElementById("webcamVideo");
const emptyPlaceholder = document.getElementById("emptyPlaceholder");
const scanOverlay = document.getElementById("scanOverlay");
const sourceTag = document.getElementById("sourceTag");

// Elemen Hasil Analisis (Landing Page)
const resultIdleState = document.getElementById("resultIdleState");
const resultActiveContent = document.getElementById("resultActiveContent");
const diagnosisCard = document.getElementById("diagnosisCard");
const severityBadge = document.getElementById("severityBadge");
const topConfidence = document.getElementById("topConfidence");
const diseaseTitle = document.getElementById("diseaseTitle");
const scientificName = document.getElementById("scientificName");
const mainProgressBar = document.getElementById("mainProgressBar");
const treatmentAdvice = document.getElementById("treatmentAdvice");
const probabilityList = document.getElementById("probabilityList");
const lastUpdated = document.getElementById("lastUpdated");

// Elemen Halaman Riwayat
const historyEmptyState = document.getElementById("historyEmptyState");
const historyGrid = document.getElementById("historyGrid");
const btnClearHistory = document.getElementById("btnClearHistory");

let mediaStream = null;
let scanHistory = [];
let currentImageSrc = "";

// 1. Perpindahan Halaman: Landing Page vs History Page
tabScan.addEventListener("click", () => {
  tabScan.classList.add("active");
  tabHistory.classList.remove("active");
  pageScan.classList.remove("hidden");
  pageHistory.classList.add("hidden");
});

tabHistory.addEventListener("click", () => {
  tabHistory.classList.add("active");
  tabScan.classList.remove("active");
  pageHistory.classList.remove("hidden");
  pageScan.classList.add("hidden");
});

// 2. Koneksi WebSocket ke Backend FastAPI (/ws)
function connectWebSocket() {
  const protocol = window.location.protocol === "https:" ? "wss:" : "ws:";
  const wsUrl = `${protocol}//${window.location.host}/ws`;
  const socket = new WebSocket(wsUrl);

  socket.onopen = () => {
    wsStatus.className = "status-badge status-online";
    wsStatusText.textContent = "Terhubung ke Server & Alat";
  };

  socket.onmessage = (event) => {
    const data = JSON.parse(event.data);
    if (data.image_base64) {
      stopWebcam();
      currentImageSrc = `data:image/jpeg;base64,${data.image_base64}`;
      previewImage.src = currentImageSrc;
      previewImage.classList.remove("hidden");
      emptyPlaceholder.classList.add("hidden");
      sourceTag.textContent = "Input dari Alat IoT";
    }
    renderPredictionResult(data, sourceTag.textContent);
  };

  socket.onclose = () => {
    wsStatus.className = "status-badge status-offline";
    wsStatusText.textContent = "Terputus — Mencoba ulang...";
    setTimeout(connectWebSocket, 3000);
  };
}

// 3. Unggah File dari Perangkat
fileInput.addEventListener("change", async (e) => {
  const file = e.target.files[0];
  if (!file) return;

  stopWebcam();
  currentImageSrc = URL.createObjectURL(file);
  previewImage.src = currentImageSrc;
  previewImage.classList.remove("hidden");
  emptyPlaceholder.classList.add("hidden");
  sourceTag.textContent = "Unggahan Foto";

  await sendImageToBackend(file, "leaf.jpg", "Unggahan Foto");
});

// 4. Kontrol Kamera Webcam Langsung
btnToggleCam.addEventListener("click", async () => {
  if (mediaStream) {
    stopWebcam();
    return;
  }
  try {
    mediaStream = await navigator.mediaDevices.getUserMedia({ video: { facingMode: "environment" } });
    webcamVideo.srcObject = mediaStream;
    webcamVideo.classList.remove("hidden");
    previewImage.classList.add("hidden");
    emptyPlaceholder.classList.add("hidden");
    btnCaptureCam.classList.remove("hidden");
    btnToggleCam.textContent = "⏹ Matikan Kamera";
    sourceTag.textContent = "Kamera Live";
  } catch (err) {
    alert("Tidak dapat mengakses kamera: " + err.message);
  }
});

btnCaptureCam.addEventListener("click", () => {
  if (!mediaStream) return;
  const canvas = document.createElement("canvas");
  canvas.width = webcamVideo.videoWidth || 640;
  canvas.height = webcamVideo.videoHeight || 480;
  canvas.getContext("2d").drawImage(webcamVideo, 0, 0, canvas.width, canvas.height);

  currentImageSrc = canvas.toDataURL("image/jpeg", 0.9);
  canvas.toBlob(async (blob) => {
    if (blob) {
      await sendImageToBackend(blob, "capture.jpg", "Kamera Live");
    }
  }, "image/jpeg", 0.9);
});

function stopWebcam() {
  if (mediaStream) {
    mediaStream.getTracks().forEach((track) => track.stop());
    mediaStream = null;
  }
  webcamVideo.classList.add("hidden");
  btnCaptureCam.classList.add("hidden");
  btnToggleCam.textContent = "📷 Kamera Live";
}

// 5. Kirim Gambar ke Endpoint /predict di app.py
async function sendImageToBackend(fileOrBlob, filename = "leaf.jpg", sourceLabel = "Pemindaian") {
  scanOverlay.classList.remove("hidden");
  const formData = new FormData();
  formData.append("file", fileOrBlob, filename);

  try {
    const response = await fetch("/predict", {
      method: "POST",
      body: formData
    });
    if (!response.ok) throw new Error("Gagal memproses gambar di server");
    const result = await response.json();
    renderPredictionResult(result, sourceLabel);
  } catch (error) {
    console.error(error);
    alert("Terjadi kesalahan saat menghubungi server AI: " + error.message);
  } finally {
    scanOverlay.classList.add("hidden");
  }
}

// 6. Tampilkan Hasil Diagnosis & Simpan ke Halaman Riwayat
function renderPredictionResult(data, sourceLabel = "Pemindaian") {
  const rawLabel = data.disease;
  const confidence = Number(data.confidence || 0).toFixed(1);
  if (!rawLabel || Number(confidence) <= 0) return;

  // Sembunyikan state kosong, tampilkan hasil nyata
  resultIdleState.classList.add("hidden");
  resultActiveContent.classList.remove("hidden");
  lastUpdated.classList.remove("hidden");

  const info = DISEASE_INFO[rawLabel] || {
    title: rawLabel,
    scientific: "Camellia sinensis — Hasil klasifikasi model",
    severity: "Terdeteksi",
    stateClass: "state-warning",
    advice: "Periksa kondisi fisik daun di lapangan dan sesuaikan tindakan pengendalian hama/penyakit."
  };

  diagnosisCard.className = `diagnosis-card ${info.stateClass}`;
  severityBadge.textContent = info.severity;
  topConfidence.textContent = `${confidence}%`;
  diseaseTitle.textContent = info.title;
  scientificName.textContent = info.scientific;
  mainProgressBar.style.width = `${Math.min(100, Math.max(0, confidence))}%`;
  treatmentAdvice.textContent = info.advice;

  const nowStr = new Date().toLocaleTimeString("id-ID", { hour: "2-digit", minute: "2-digit", second: "2-digit" });
  lastUpdated.textContent = `Update: ${nowStr}`;

  // Render daftar skor probabilitas seluruh kelas (Read-Only)
  const probs = data.probabilities || {};
  const sortedEntries = Object.entries(probs).sort((a, b) => b[1] - a[1]);

  probabilityList.innerHTML = "";
  sortedEntries.forEach(([label, score], index) => {
    const val = Number(score).toFixed(1);
    const item = document.createElement("div");
    item.className = `prob-item ${index === 0 ? "is-top" : ""}`;
    item.innerHTML = `
      <div class="prob-row">
        <span>${label}</span>
        <span>${val}%</span>
      </div>
      <div class="prob-bar-bg">
        <div class="prob-bar-fill" style="width: ${Math.min(100, Math.max(0, val))}%"></div>
      </div>
    `;
    probabilityList.appendChild(item);
  });

  // Simpan ke daftar halaman riwayat
  scanHistory.unshift({
    title: info.title,
    confidence: confidence,
    severity: info.severity,
    time: nowStr,
    source: sourceLabel,
    image: currentImageSrc
  });
  renderHistoryPage();
}

function renderHistoryPage() {
  historyBadge.textContent = scanHistory.length;

  if (scanHistory.length === 0) {
    historyEmptyState.classList.remove("hidden");
    historyGrid.classList.add("hidden");
    btnClearHistory.classList.add("hidden");
    return;
  }

  historyEmptyState.classList.add("hidden");
  historyGrid.classList.remove("hidden");
  btnClearHistory.classList.remove("hidden");

  historyGrid.innerHTML = "";
  scanHistory.forEach((item) => {
    const card = document.createElement("article");
    card.className = "history-card";
    card.innerHTML = `
      ${item.image ? `<img src="${item.image}" alt="${item.title}" class="history-thumb" />` : ""}
      <div class="history-body">
        <div class="history-meta">
          <span>${item.source}</span>
          <span>${item.time}</span>
        </div>
        <h4 class="history-title">${item.title}</h4>
        <div class="history-conf">Akurasi: ${item.confidence}% • ${item.severity}</div>
      </div>
    `;
    historyGrid.appendChild(card);
  });
}

btnClearHistory.addEventListener("click", () => {
  scanHistory = [];
  renderHistoryPage();
});

// Mulai koneksi WebSocket (tanpa mengisi hasil palsu di awal)
connectWebSocket();