import io
import json
import numpy as np
import tensorflow as tf
from PIL import Image
from fastapi import FastAPI, WebSocket, UploadFile, File
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse

app = FastAPI()

# 1. Muat model Keras & konfigurasi kelas
model = tf.keras.models.load_model("model_daun_teh.keras")
with open("model_config.json", "r") as f:
    config = json.load(f)

CLASS_NAMES = config.get("class_names", ["Sehat", "Algal Spot", "Brown Blight", "Bird Eye Spot", "Gray Blight"])
IMG_SIZE = tuple(config.get("img_size", [224, 224]))

connected_uis = []

# Menyajikan folder "Ui" sesuai struktur Explorer Anda
app.mount("/Ui", StaticFiles(directory="Ui"), name="Ui")

@app.get("/")
async def serve_ui():
    return FileResponse("Ui/index.html")

@app.websocket("/ws")
async def websocket_endpoint(ws: WebSocket):
    await ws.accept()
    connected_uis.append(ws)
    try:
        while True:
            await ws.receive_text()
    except Exception:
        if ws in connected_uis:
            connected_uis.remove(ws)

@app.post("/predict")
async def predict_leaf(file: UploadFile = File(...)):
    image_bytes = await file.read()
    img = Image.open(io.BytesIO(image_bytes)).convert("RGB").resize(IMG_SIZE)
    
    img_array = np.expand_dims(np.array(img, dtype=np.float32) / 255.0, axis=0)
    
    preds = model.predict(img_array)[0]
    top_idx = int(np.argmax(preds))
    
    result_payload = {
        "disease": CLASS_NAMES[top_idx],
        "confidence": round(float(preds[top_idx]) * 100, 2),
        "probabilities": {
            CLASS_NAMES[i]: round(float(preds[i]) * 100, 2)
            for i in range(len(CLASS_NAMES))
        }
    }

    for client in list(connected_uis):
        try:
            await client.send_text(json.dumps(result_payload))
        except Exception:
            connected_uis.remove(client)
            return result_payload