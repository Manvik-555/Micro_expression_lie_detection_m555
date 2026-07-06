import cv2
import os

# Create folders for emotions
emotions = ['happy', 'sad', 'angry', 'neutral']
for emotion in emotions:
    os.makedirs(f'dataset/{emotion}', exist_ok=True)

# Load face detector
face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')

# Check if Haar Cascade loaded correctly
if face_cascade.empty():
    print("Error: Haar Cascade file not loaded!")
    exit()

cap = cv2.VideoCapture(0)

# Check if webcam opened
if not cap.isOpened():
    print("Error: Webcam not accessible!")
    exit()

count = 0  # Image counter

while True:
    ret, frame = cap.read()
    if not ret:
        print("Error: Can't read frame!")
        break

    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    faces = face_cascade.detectMultiScale(gray, 1.3, 5)

    # Draw box and instructions
    for (x, y, w, h) in faces:
        cv2.rectangle(frame, (x, y), (x+w, y+h), (0, 255, 0), 2)
    
    cv2.putText(frame, 'Press 1: Happy | 2: Sad | 3: Angry | 4: Neutral | q: Quit', (10, 30), 
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
    cv2.imshow('Capture Dataset', frame)

    key = cv2.waitKey(1)
    
    # Save images when number keys 1-4 are pressed
    if key in [ord('1'), ord('2'), ord('3'), ord('4')]:
        if len(faces) == 0:
            print("Warning: No face detected. Can't save image!")
            continue  # Skip saving if no face

        # Use the FIRST face detected (even if multiple exist)
        (x, y, w, h) = faces[0]
        emotion_index = key - ord('1')  # 0=happy, 1=sad, etc.
        emotion = emotions[emotion_index]
        
        # Save the face region only
        face_roi = gray[y:y+h, x:x+w]  # Crop face
        face_roi = cv2.resize(face_roi, (100, 100))  # Resize to 100x100 pixels
        cv2.imwrite(f'dataset/{emotion}/{count}.jpg', face_roi)
        print(f'Saved {emotion} image {count}')
        count += 1

    elif key == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()