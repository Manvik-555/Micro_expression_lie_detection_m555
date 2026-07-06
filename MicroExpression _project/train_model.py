import numpy as np
import cv2
import os
from tensorflow.keras import layers, models

# Load dataset
emotions = ['happy', 'sad', 'angry', 'neutral']
X = []  # Images
y = []  # Labels

for label, emotion in enumerate(emotions):
    folder = f'dataset/{emotion}'
    for filename in os.listdir(folder):
        img = cv2.imread(os.path.join(folder, filename), cv2.IMREAD_GRAYSCALE)
        img = img / 255.0  # Normalize pixel values (0-1)
        X.append(img)
        y.append(label)

X = np.array(X).reshape(-1, 100, 100, 1)  # Reshape for CNN
y = np.array(y)

# Build a simple CNN model
model = models.Sequential([
    layers.Conv2D(32, (3, 3), activation='relu', input_shape=(100, 100, 1)),
    layers.MaxPooling2D((2, 2)),
    layers.Conv2D(64, (3, 3), activation='relu'),
    layers.MaxPooling2D((2, 2)),
    layers.Flatten(),
    layers.Dense(64, activation='relu'),
    layers.Dense(len(emotions), activation='softmax')  # Output layer
])

model.compile(optimizer='adam',
              loss='sparse_categorical_crossentropy',
              metrics=['accuracy'])

# Train the model
model.fit(X, y, epochs=10, validation_split=0.2)

# Save the trained model
model.save('emotion_model.h5')
print("Model trained and saved!")
from tensorflow.keras.preprocessing.image import ImageDataGenerator

# Add this after loading the dataset (X and y)
datagen = ImageDataGenerator(
    rotation_range=20,      # Rotate images slightly
    width_shift_range=0.2,  # Shift horizontally
    height_shift_range=0.2, # Shift vertically
    horizontal_flip=True    # Flip images
)

# Replace model.fit(...) with:
model.fit(datagen.flow(X, y, batch_size=32),
           epochs=20,  # Train longer
           validation_split=0.2)
model = models.Sequential([
    layers.Conv2D(32, (3,3), activation='relu', input_shape=(100,100,1)),
    layers.MaxPooling2D(2,2),
    layers.Conv2D(64, (3,3), activation='relu'),
    layers.MaxPooling2D(2,2),
    layers.Conv2D(128, (3,3), activation='relu'),
    layers.MaxPooling2D(2,2),
    layers.Flatten(),
    layers.Dense(256, activation='relu'),
    layers.Dropout(0.5),  # Reduces overfitting
    layers.Dense(len(emotions), activation='softmax')
])