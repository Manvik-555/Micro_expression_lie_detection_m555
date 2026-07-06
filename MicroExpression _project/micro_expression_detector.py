import cv2
import numpy as np
from tensorflow.keras.models import load_model

# Load model and Haar Cascade
model = load_model('emotion_model.h5')
emotions = ['happy', 'sad', 'angry', 'neutral']
face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')

cap = cv2.VideoCapture(0)

while True:
    ret, frame = cap.read()
    if not ret:
        break

    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    faces = face_cascade.detectMultiScale(gray, 1.3, 5)

    for (x, y, w, h) in faces:
        # Preprocess the face (same as training)
        face_roi = gray[y:y+h, x:x+w]
        face_roi = cv2.resize(face_roi, (100, 100)) / 255.0
        face_roi = face_roi.reshape(1, 100, 100, 1)  # Reshape for model

        # Predict emotion
        prediction = model.predict(face_roi)
        emotion = emotions[np.argmax(prediction)]

        # Display the emotion
        cv2.rectangle(frame, (x, y), (x+w, y+h), (0, 255, 0), 2)
        cv2.putText(frame, f'Emotion: {emotion}', (x, y-10), 
                    cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 0), 2)

    cv2.imshow('Micro-Expression Detector', frame)
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
# Inside the for loop:
face_roi = gray[y:y+h, x:x+w]
face_roi = cv2.resize(face_roi, (100, 100))  # Match training size
face_roi = face_roi / 255.0  # Normalize (critical!)
face_roi = face_roi.reshape(1, 100, 100, 1)  # Reshape for the model
# Add to micro_expression_detector.py:
test_img = cv2.imread("test_sad.jpg", cv2.IMREAD_GRAYSCALE)
test_img = cv2.resize(test_img, (100, 100)) / 255