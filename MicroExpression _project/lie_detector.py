import cv2
import numpy as np
from tensorflow.keras.models import load_model

# Load model and setup
model = load_model('emotion_model.h5')
emotions = ['happy', 'sad', 'angry', 'neutral']
face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')

cap = cv2.VideoCapture(0)
baseline_emotion = None
lie_counter = 0

# Function to get dominant emotion
def get_emotion(face_roi):
    face_roi = cv2.resize(face_roi, (100, 100)) / 255.0
    face_roi = face_roi.reshape(1, 100, 100, 1)
    prediction = model.predict(face_roi)
    return emotions[np.argmax(prediction)]

# Step 1: Set baseline emotion (normal state)
print("Setting baseline emotion... Stay neutral for 5 seconds.")
baseline_emotions = []
start_time = cv2.getTickCount()

while (cv2.getTickCount() - start_time)/cv2.getTickFrequency() < 5:  # 5 seconds
    ret, frame = cap.read()
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    faces = face_cascade.detectMultiScale(gray, 1.3, 5)
    
    if len(faces) > 0:
        x, y, w, h = faces[0]
        face_roi = gray[y:y+h, x:x+w]
        emotion = get_emotion(face_roi)
        baseline_emotions.append(emotion)
    
cv2.imshow('Baseline', frame)
cv2.waitKey(1)

# Most frequent emotion during baseline
baseline_emotion = max(set(baseline_emotions), key=baseline_emotions.count)
print(f"Baseline emotion set to: {baseline_emotion}")

# Step 2: Detect sudden emotion shifts
print("Ask a question (e.g., 'Did you eat the cookie?')...")
while True:
    ret, frame = cap.read()
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    faces = face_cascade.detectMultiScale(gray, 1.3, 5)

    for (x, y, w, h) in faces:
        face_roi = gray[y:y+h, x:x+w]
        emotion = get_emotion(face_roi)
        
        # Draw emotion and lie counter
        cv2.rectangle(frame, (x, y), (x+w, y+h), (0, 255, 0), 2)
        cv2.putText(frame, f'Now: {emotion}', (x, y-40), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
        cv2.putText(frame, f'Baseline: {baseline_emotion}', (x, y-10), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
        
        # Check for sudden emotion change
        if emotion != baseline_emotion:
            lie_counter += 1
        else:
            lie_counter = max(0, lie_counter - 1)
        
        # Simple lie probability
        cv2.putText(frame, f'Lie Score: {lie_counter}', (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)

    cv2.imshow('Lie Detector', frame)
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()