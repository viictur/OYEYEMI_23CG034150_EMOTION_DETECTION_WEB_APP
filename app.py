import os
import cv2
import numpy as np
import sqlite3
from datetime import datetime
from flask import Flask, render_template, request, jsonify
from tensorflow.keras.models import load_model
from PIL import Image

MODEL_PATH = 'emotion_detector_cnn_model.h5'
DATABASE_PATH = 'user_emotion_data.db'
UPLOAD_FOLDER = 'static/uploads' 

EMOTION_LABELS = ['Angry', 'Disgust', 'Fear', 'Happy', 'Neutral', 'Sad', 'Surprise']
IMG_SIZE = 48 

app = Flask(__name__)
app.config['UPLOAD_FOLDER'] = UPLOAD_FOLDER


def init_db():
    """Initializes the SQLite database and table."""
    conn = sqlite3.connect(DATABASE_PATH)
    c = conn.cursor()
    c.execute('''
        CREATE TABLE IF NOT EXISTS detections (
            id INTEGER PRIMARY KEY,
            timestamp TEXT,
            username TEXT,
            emotion_result TEXT,
            image_path TEXT 
        )
    ''')
    conn.commit()
    conn.close()

def log_detection(username, emotion, image_path=None):
    """Logs the detection result into the database."""
    conn = sqlite3.connect(DATABASE_PATH)
    c = conn.cursor()
    timestamp = datetime.now().isoformat()
    c.execute("INSERT INTO detections (timestamp, username, emotion_result, image_path) VALUES (?, ?, ?, ?)",
              (timestamp, username, emotion, image_path))
    conn.commit()
    conn.close()


try:
    model = load_model(MODEL_PATH)
    face_classifier = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')
    print("Model and Face Detector loaded successfully.")
except Exception as e:
    print(f"Error loading model or face detector: {e}")
    model = None
    face_classifier = None

def preprocess_and_predict(image_array):
    """
    Detects faces, preprocesses the face image, and predicts the emotion.
    Returns the predicted emotion string.
    """
    if model is None or face_classifier is None:
        return "Model Error"

    gray = cv2.cvtColor(image_array, cv2.COLOR_BGR2GRAY)
    faces = face_classifier.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5, minSize=(30, 30))

    if len(faces) == 0:
        return "No Face Detected"

    (x, y, w, h) = max(faces, key=lambda rect: rect[2] * rect[3]) 
    
    roi_gray = gray[y:y+h, x:x+w]
    cropped_img = cv2.resize(roi_gray, (IMG_SIZE, IMG_SIZE))
    cropped_img = cropped_img.astype('float32') / 255.0
    cropped_img = np.expand_dims(cropped_img, axis=0) 
    cropped_img = np.expand_dims(cropped_img, axis=-1) 


    predictions = model.predict(cropped_img)
    max_index = np.argmax(predictions[0])
    predicted_emotion = EMOTION_LABELS[max_index]

    return predicted_emotion


@app.route('/', methods=['GET'])
def index():
    """Renders the main web application page."""
    return render_template('index.html')

@app.route('/upload_image', methods=['POST'])
def upload_image():
    """Handles image file uploads for emotion detection."""
    if 'image' not in request.files:
        return jsonify({'error': 'No image file provided'}), 400

    file = request.files['image']
    username = request.form.get('username', 'Anonymous_Image_User')

    if file.filename == '':
        return jsonify({'error': 'No selected file'}), 400

    if file:
        timestamp = datetime.now().strftime("%Y%m%d%H%M%S")
        filename = f"{username}_{timestamp}_{file.filename}"
        filepath = os.path.join(app.config['UPLOAD_FOLDER'], filename)
        
        os.makedirs(app.config['UPLOAD_FOLDER'], exist_ok=True)
        file.save(filepath)

        img = cv2.imread(filepath)
        if img is None:
            log_detection(username, "Error: Invalid image file", filepath)
            return jsonify({'error': 'Error reading image file'}), 500

        emotion_result = preprocess_and_predict(img)
        
        log_detection(username, emotion_result, filepath)

        return jsonify({'result': emotion_result, 'username': username})

@app.route('/detect_live', methods=['POST'])
def detect_live():
    """Handles base64 image data from a live webcam for emotion detection."""
    data = request.get_json()
    base64_img = data.get('image', None)
    username = data.get('username', 'Anonymous_Live_User')

    if not base64_img:
        return jsonify({'error': 'No image data provided'}), 400

    try:
        nparr = np.frombuffer(base64.b64decode(base64_img), np.uint8)
        img = cv2.imdecode(nparr, cv2.IMREAD_COLOR)

        if img is None:
            return jsonify({'error': 'Error decoding image data'}), 500

        emotion_result = preprocess_and_predict(img)
        
        log_detection(username, emotion_result, image_path=None)

        return jsonify({'result': emotion_result, 'username': username})
    except Exception as e:
        print(f"Live detection error: {e}")
        return jsonify({'error': str(e)}), 500

if __name__ == '__main__':
    init_db()
    
    # Run the Flask app
    # For local development:
    # app.run(debug=True, port=5001)
    # For production/hosting, you will use gunicorn or a similar WSGI server.
    # e.g., gunicorn app:app -b 0.0.0.0:$PORT
    port = int(os.environ.get('PORT', 5001))
    app.run(host='0.0.0.0', port=port)