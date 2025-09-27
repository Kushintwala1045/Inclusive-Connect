from flask import Flask, request, jsonify
from flask_cors import CORS
import cv2
import numpy as np
import base64
import pickle
import mediapipe as mp

# Initialize Flask app and allow cross-origin requests
app = Flask(__name__)
# IMPORTANT: This allows your web browser (different port/protocol) to talk to the server
CORS(app)

# Load the trained model
try:
    with open('./model.p', 'rb') as f:
        model = pickle.load(f)['model']
except FileNotFoundError:
    print("Error: 'model.p' file not found. Please ensure the model is trained.")
    model = None

# Initialize MediaPipe Hands
mp_hands = mp.solutions.hands
# Set static_image_mode=False for continuous video stream processing
hands = mp_hands.Hands(static_image_mode=False, min_detection_confidence=0.5, min_tracking_confidence=0.5)

labels_dict = {
    0: 'I love You', 1: 'A', 2: 'B'
}


@app.route('/recognize', methods=['POST'])
def recognize_sign():
    """
    Receives image data, processes it with the trained model, and returns the single prediction.
    """
    if not model:
        return jsonify({"prediction": "Model not loaded"}), 500

    try:
        # Get image data from the request
        img_data_b64 = request.json['image']
        # The base64 string starts with a data URI prefix, we need the part after the comma
        img_data_bytes = base64.b64decode(img_data_b64.split(',')[1])
        img_np = np.frombuffer(img_data_bytes, np.uint8)
        # Decode image data into an OpenCV frame
        frame = cv2.imdecode(img_np, cv2.IMREAD_COLOR)

        if frame is None:
            return jsonify({"prediction": "Invalid image data"}), 400

        # Process frame with MediaPipe
        frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = hands.process(frame_rgb)

        predicted_character = "No Hand Detected"

        if results.multi_hand_landmarks:
            for hand_landmarks in results.multi_hand_landmarks:
                data_aux = []
                x_ = []
                y_ = []
                for landmark in hand_landmarks.landmark:
                    x_.append(landmark.x)
                    y_.append(landmark.y)

                # Normalize landmark coordinates
                for landmark in hand_landmarks.landmark:
                    data_aux.append(landmark.x - min(x_))
                    data_aux.append(landmark.y - min(y_))

                # Predict the sign
                if len(data_aux) == 42:
                    prediction = model.predict([np.asarray(data_aux)])
                    predicted_character = labels_dict.get(int(prediction[0]), "?")
                    break

        return jsonify({"prediction": predicted_character})

    except Exception as e:
        # Log the detailed error on the server side
        print(f"Recognition Error: {e}")
        return jsonify({"prediction": f"Internal Server Error"}), 500


if __name__ == '__main__':
    # Run server on port 5000
    app.run(host='0.0.0.0', port=5000, debug=True)
