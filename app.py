"""
Backend Flask - Reconocimiento de Emociones Faciales
=====================================================
Endpoint: POST /predict
Recibe: imagen (form-data o base64)
Retorna: JSON con emoción y confianza
"""

from flask import Flask, request, jsonify
from flask_cors import CORS
import tensorflow as tf
import numpy as np
from PIL import Image
import io
import base64
import os

app = Flask(__name__)
CORS(app)  # Permite peticiones desde Flutter/web

# ─── Configuración ────────────────────────────────────────────────
MODEL_PATH = 'emotion_model.h5'
IMG_SIZE   = 96
EMOTIONS   = ['angry', 'disgust', 'fear', 'happy', 'neutral', 'sad', 'surprise']
EMOJIS     = {'angry':'😠','disgust':'🤢','fear':'😨','happy':'😊','neutral':'😐','sad':'😢','surprise':'😲'}

# ─── Cargar modelo al iniciar ─────────────────────────────────────
print("⏳ Cargando modelo...")
model = tf.keras.models.load_model(MODEL_PATH)
print(f"✅ Modelo cargado: {MODEL_PATH}")


def procesar_imagen(img_bytes):
    """Preprocesa bytes de imagen para el modelo"""
    img = Image.open(io.BytesIO(img_bytes)).convert('RGB')
    img = img.resize((IMG_SIZE, IMG_SIZE))
    arr = np.array(img, dtype=np.float32) / 255.0
    return np.expand_dims(arr, axis=0)  # shape: (1, 96, 96, 3)


@app.route('/', methods=['GET'])
def health():
    return jsonify({'status': 'ok', 'message': 'Emotion API corriendo 🎭'})


@app.route('/predict', methods=['POST'])
def predict():
    """
    Predice la emoción de un rostro.
    Acepta:
      - Form-data: campo 'image' con archivo
      - JSON: campo 'image' con base64
    """
    try:
        # ── Obtener imagen ──────────────────────────────────────
        if 'image' in request.files:
            # Form-data (archivo)
            img_bytes = request.files['image'].read()

        elif request.is_json and 'image' in request.json:
            # JSON con base64
            b64 = request.json['image']
            if ',' in b64:
                b64 = b64.split(',')[1]  # Quitar "data:image/...;base64,"
            img_bytes = base64.b64decode(b64)

        else:
            return jsonify({'error': 'No se recibió imagen'}), 400

        # ── Preprocesar y predecir ──────────────────────────────
        img_array   = procesar_imagen(img_bytes)
        predicciones = model.predict(img_array)[0]

        # ── Construir respuesta ─────────────────────────────────
        idx      = int(np.argmax(predicciones))
        emocion  = EMOTIONS[idx]
        confianza = float(predicciones[idx]) * 100

        resultado = {
            'emotion':     emocion,
            'emoji':       EMOJIS[emocion],
            'confidence':  round(confianza, 2),
            'all_scores': {
                e: round(float(p) * 100, 2)
                for e, p in zip(EMOTIONS, predicciones)
            }
        }

        return jsonify(resultado)

    except Exception as e:
        return jsonify({'error': str(e)}), 500


if __name__ == '__main__':
    app.run(host='0.0.0.0', port=5000, debug=False)
