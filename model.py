import numpy as np
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Conv2D, MaxPooling2D, Flatten, Dense, Dropout, BatchNormalization
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.optimizers import Adam
import os

# --- Configuration ---
# You need to have your dataset downloaded and structured like this:
# dataset/
# ├── train/
# │   ├── happy/
# │   ├── sad/
# │   └── ...
# └── test/
#     ├── happy/
#     ├── sad/
#     └── ...
DATASET_DIR = 'dataset' 
MODEL_FILE_NAME = 'emotion_detector_cnn_model.h5'
IMG_SIZE = 48
BATCH_SIZE = 64
EPOCHS = 30
NUM_CLASSES = 7 # Adjust based on your dataset (e.g., Angry, Disgust, Fear, Happy, Neutral, Sad, Surprise)

def create_model(input_shape, num_classes):
    """Defines the CNN model architecture."""
    model = Sequential([
        Conv2D(32, (3, 3), activation='relu', input_shape=input_shape),
        BatchNormalization(),
        MaxPooling2D(pool_size=(2, 2)),
        Dropout(0.25),

        Conv2D(64, (3, 3), activation='relu'),
        BatchNormalization(),
        MaxPooling2D(pool_size=(2, 2)),
        Dropout(0.25),

        Conv2D(128, (3, 3), activation='relu'),
        BatchNormalization(),
        MaxPooling2D(pool_size=(2, 2)),
        Dropout(0.25),

        Flatten(),
        Dense(256, activation='relu'),
        BatchNormalization(),
        Dropout(0.5),
        Dense(num_classes, activation='softmax')
    ])
    return model

def train_and_save_model():
    """Sets up data generators, trains the model, and saves it."""
    if not os.path.isdir(DATASET_DIR):
        print(f"ERROR: Dataset directory '{DATASET_DIR}' not found. Please download and structure your data.")
        return

    train_datagen = ImageDataGenerator(
        rescale=1./255,
        rotation_range=15,
        width_shift_range=0.1,
        height_shift_range=0.1,
        shear_range=0.1,
        zoom_range=0.1,
        horizontal_flip=True,
        fill_mode='nearest'
    )
    test_datagen = ImageDataGenerator(rescale=1./255) 


    train_generator = train_datagen.flow_from_directory(
        os.path.join(DATASET_DIR, 'train'),
        target_size=(IMG_SIZE, IMG_SIZE),
        batch_size=BATCH_SIZE,
        color_mode='grayscale',
        class_mode='categorical'
    )

    validation_generator = test_datagen.flow_from_directory(
        os.path.join(DATASET_DIR, 'test'),
        target_size=(IMG_SIZE, IMG_SIZE),
        batch_size=BATCH_SIZE,
        color_mode='grayscale',
        class_mode='categorical'
    )
    
    global class_labels
    class_labels = list(train_generator.class_indices.keys())
    print("Detected Emotions:", class_labels)
    
    model = create_model((IMG_SIZE, IMG_SIZE, 1), NUM_CLASSES)
    model.compile(optimizer=Adam(learning_rate=0.001), 
                  loss='categorical_crossentropy', 
                  metrics=['accuracy'])
    
    model.summary()
    
    print("Starting Model Training...")
    model.fit(
        train_generator,
        steps_per_epoch=train_generator.samples // BATCH_SIZE,
        epochs=EPOCHS,
        validation_data=validation_generator,
        validation_steps=validation_generator.samples // BATCH_SIZE
    )
    
    model.save(MODEL_FILE_NAME)
    print(f"\nModel training complete and saved as '{MODEL_FILE_NAME}'")

if __name__ == '__main__':
    train_and_save_model()