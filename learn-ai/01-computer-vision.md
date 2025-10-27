# 📸 Computer Vision - Complete Guide

> How machines see and understand images

---

## 📖 Table of Contents

1. [Introduction to Computer Vision](#introduction)
2. [How Computers See Images](#how-computers-see)
3. [Image Preprocessing](#image-preprocessing)
4. [Convolutional Neural Networks (CNNs)](#cnns)
5. [Transfer Learning](#transfer-learning)
6. [Object Detection](#object-detection)
7. [Image Segmentation](#image-segmentation)
8. [Face Recognition](#face-recognition)
9. [Practical Projects](#practical-projects)
10. [Advanced Topics](#advanced-topics)

---

## 🌟 Introduction to Computer Vision

### What is Computer Vision?

**Computer Vision** = Teaching computers to understand and interpret visual information (images and videos).

```
Human Vision:
Eyes capture light → Brain processes → Understand scene
"I see a dog!"

Computer Vision:
Camera captures pixels → Neural network processes → Classify image
"95% confidence: Dog"
```

### Real-World Applications

**Everyday AI You Use:**
```
📱 Face ID/Unlock: Face Recognition
📷 Instagram Filters: Face Detection + AR
🚗 Tesla Autopilot: Object Detection + Tracking
📸 Google Photos: Image Classification + Search
🏥 Medical Imaging: Disease Detection
🛒 Amazon Go: Product Recognition
📦 Warehouse Robots: Object Detection + Navigation
```

---

## 👁️ How Computers See Images

### The Pixel Representation

**What you see:**
```
🐱 [Beautiful cat picture]
```

**What computer sees:**
```
Array of numbers (0-255):
[
  [[120, 89, 67], [118, 87, 65], ...],  ← Row 1
  [[122, 91, 69], [119, 88, 66], ...],  ← Row 2
  ...
]
     ↑
  [R, G, B] for each pixel
```

### Image Dimensions

**Grayscale Image:**
```python
import numpy as np
from PIL import Image

img = Image.open('cat.jpg').convert('L')  # L = grayscale
img_array = np.array(img)

print(img_array.shape)  # (height, width)
# Example: (256, 256) = 256x256 pixels
# Values: 0 (black) to 255 (white)

# Visualize
import matplotlib.pyplot as plt
plt.imshow(img_array, cmap='gray')
plt.show()
```

**Color Image (RGB):**
```python
img = Image.open('cat.jpg')
img_array = np.array(img)

print(img_array.shape)  # (height, width, channels)
# Example: (256, 256, 3) = 256x256 pixels, 3 color channels

# Channels:
# [:, :, 0] = Red channel
# [:, :, 1] = Green channel
# [:, :, 2] = Blue channel

# Visualize each channel
fig, axes = plt.subplots(1, 3, figsize=(15, 5))
axes[0].imshow(img_array[:, :, 0], cmap='Reds')
axes[0].set_title('Red Channel')
axes[1].imshow(img_array[:, :, 1], cmap='Greens')
axes[1].set_title('Green Channel')
axes[2].imshow(img_array[:, :, 2], cmap='Blues')
axes[2].set_title('Blue Channel')
plt.show()
```

### Why Images Are Hard for Regular Neural Networks

**Problem:**
```
Image: 256x256x3 = 196,608 pixels
Regular NN: Each pixel connects to every neuron
Hidden layer: 1000 neurons
Parameters: 196,608 × 1000 = 196 MILLION weights!

Issues:
❌ Too many parameters (overfitting)
❌ Doesn't understand spatial structure
❌ Loses local patterns (edges, shapes)
❌ Position-dependent (cat in corner ≠ cat in center)
```

**Solution: Convolutional Neural Networks (CNNs)!**

---

## 🔧 Image Preprocessing

### Loading and Resizing Images

```python
import cv2
from PIL import Image
import numpy as np

# Method 1: Using PIL
img = Image.open('cat.jpg')
img_resized = img.resize((224, 224))  # Standard size for many models

# Method 2: Using OpenCV
img = cv2.imread('cat.jpg')
img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)  # OpenCV uses BGR!
img_resized = cv2.resize(img, (224, 224))

# Convert to array
img_array = np.array(img_resized)
```

### Normalization

```python
# Why normalize?
# Neural networks work best with values close to 0

# Method 1: Scale to 0-1
img_normalized = img_array / 255.0

# Method 2: Standardize (mean=0, std=1)
mean = np.array([0.485, 0.456, 0.406])  # ImageNet statistics
std = np.array([0.229, 0.224, 0.225])
img_standardized = (img_array / 255.0 - mean) / std

# Method 3: Using Keras
from keras.applications.vgg16 import preprocess_input
img_preprocessed = preprocess_input(img_array)
```

### Data Augmentation (IMPORTANT!)

```python
from keras.preprocessing.image import ImageDataGenerator

# Create augmentation generator
datagen = ImageDataGenerator(
    rotation_range=40,          # Rotate up to 40 degrees
    width_shift_range=0.2,      # Shift horizontally
    height_shift_range=0.2,     # Shift vertically
    shear_range=0.2,            # Shear transformation
    zoom_range=0.2,             # Zoom in/out
    horizontal_flip=True,       # Flip left-right
    vertical_flip=False,        # Don't flip up-down (usually)
    fill_mode='nearest',        # Fill missing pixels
    brightness_range=[0.8, 1.2] # Adjust brightness
)

# Generate augmented images
aug_generator = datagen.flow_from_directory(
    'train_data/',
    target_size=(224, 224),
    batch_size=32,
    class_mode='categorical'
)

# Visualize augmentations
img = Image.open('cat.jpg')
img_array = np.array(img).reshape((1,) + img.shape)

fig, axes = plt.subplots(2, 5, figsize=(15, 6))
for i, ax in enumerate(axes.flat):
    aug_img = datagen.flow(img_array, batch_size=1)[0].astype('uint8')
    ax.imshow(aug_img[0])
    ax.axis('off')
plt.suptitle('Data Augmentation Examples')
plt.show()
```

### Batch Processing

```python
# Process entire directory
import os
from tqdm import tqdm

def preprocess_dataset(input_dir, output_dir, target_size=(224, 224)):
    os.makedirs(output_dir, exist_ok=True)
    
    for filename in tqdm(os.listdir(input_dir)):
        if filename.endswith(('.jpg', '.jpeg', '.png')):
            # Load
            img_path = os.path.join(input_dir, filename)
            img = Image.open(img_path)
            
            # Resize
            img_resized = img.resize(target_size)
            
            # Save
            output_path = os.path.join(output_dir, filename)
            img_resized.save(output_path)
    
    print(f"Processed {len(os.listdir(input_dir))} images")

# Use it
preprocess_dataset('raw_images/', 'processed_images/')
```

---

## 🧠 Convolutional Neural Networks (CNNs)

### What Makes CNNs Special?

**Three Key Concepts:**

#### 1. **Convolution (Finding Patterns)**

```
Think: Sliding window detector

Image:        Filter/Kernel (3x3):
[1 2 3 4 5]   [1 0 -1]
[6 7 8 9 0]   [1 0 -1]
[1 2 3 4 5]   [1 0 -1]

Slide filter over image:
- Multiply overlapping values
- Sum results
- Move to next position

Result: Feature map (detects vertical edges!)
```

**Visual Example:**
```python
import cv2
import numpy as np

# Load image
img = cv2.imread('photo.jpg', 0)  # Grayscale

# Edge detection kernel
kernel = np.array([
    [-1, -1, -1],
    [-1,  8, -1],
    [-1, -1, -1]
])

# Apply convolution
edges = cv2.filter2D(img, -1, kernel)

# Display
plt.subplot(121), plt.imshow(img, cmap='gray')
plt.title('Original'), plt.axis('off')
plt.subplot(122), plt.imshow(edges, cmap='gray')
plt.title('Edges Detected'), plt.axis('off')
plt.show()
```

#### 2. **Pooling (Reducing Size)**

```
Why: Reduce computation, focus on important features

Max Pooling (2x2):
Input (4x4):          Output (2x2):
[1  3  2  4]          
[5  6  7  8]    →     [6  8]
[9  2  3  1]          [9  5]
[4  5  2  0]

Takes maximum value in each 2x2 region
Result: 4x4 → 2x2 (75% reduction!)
```

**Types of Pooling:**
```python
from keras.layers import MaxPooling2D, AveragePooling2D

# Max Pooling (most common)
MaxPooling2D(pool_size=(2, 2))

# Average Pooling
AveragePooling2D(pool_size=(2, 2))

# Global Average Pooling (entire feature map → 1 value)
GlobalAveragePooling2D()
```

#### 3. **Local Connectivity (Spatial Structure)**

```
Regular NN: Every pixel connects to every neuron
CNN: Each neuron only looks at small region

Regular NN:              CNN:
[Full Image]             [3x3 Region]
     ↓                        ↓
[All Neurons]            [One Neuron]

Benefits:
✅ Fewer parameters
✅ Preserves spatial structure
✅ Translation invariant (cat anywhere = recognized)
```

### Building a CNN from Scratch

```python
from tensorflow import keras
from keras.models import Sequential
from keras.layers import Conv2D, MaxPooling2D, Flatten, Dense, Dropout

# Simple CNN Architecture
model = Sequential([
    # Block 1: Learn simple features (edges, colors)
    Conv2D(32, (3, 3), activation='relu', input_shape=(224, 224, 3)),
    MaxPooling2D(2, 2),
    
    # Block 2: Learn shapes
    Conv2D(64, (3, 3), activation='relu'),
    MaxPooling2D(2, 2),
    
    # Block 3: Learn complex patterns
    Conv2D(128, (3, 3), activation='relu'),
    MaxPooling2D(2, 2),
    
    # Flatten for dense layers
    Flatten(),
    
    # Classification layers
    Dense(512, activation='relu'),
    Dropout(0.5),
    Dense(10, activation='softmax')  # 10 classes
])

# Summary
model.summary()

# Compile
model.compile(
    optimizer='adam',
    loss='categorical_crossentropy',
    metrics=['accuracy']
)

# Train
history = model.fit(
    train_generator,
    epochs=50,
    validation_data=val_generator,
    callbacks=[
        keras.callbacks.EarlyStopping(patience=5),
        keras.callbacks.ModelCheckpoint('best_model.h5', save_best_only=True)
    ]
)
```

### Understanding CNN Layers

**What each layer learns:**

```python
# Visualize layer outputs
from keras.models import Model

# Get intermediate layers
layer_outputs = [layer.output for layer in model.layers[:8]]
visualization_model = Model(inputs=model.input, outputs=layer_outputs)

# Predict on image
img = load_and_preprocess_image('cat.jpg')
feature_maps = visualization_model.predict(img[np.newaxis, ...])

# Visualize
layer_names = [layer.name for layer in model.layers[:8]]
for layer_name, feature_map in zip(layer_names, feature_maps):
    if len(feature_map.shape) == 4:  # Conv layer
        n_features = feature_map.shape[-1]
        size = feature_map.shape[1]
        
        display_grid = np.zeros((size, size * min(n_features, 8)))
        
        for i in range(min(n_features, 8)):
            x = feature_map[0, :, :, i]
            x = (x - x.mean()) / x.std()
            x = np.clip(x, 0, 1)
            display_grid[:, i * size:(i + 1) * size] = x
        
        plt.figure(figsize=(15, 15))
        plt.title(layer_name)
        plt.imshow(display_grid, cmap='viridis')
        plt.show()

# Early layers: Simple patterns (edges, corners)
# Middle layers: Shapes, textures
# Deep layers: Complex patterns (eyes, ears, fur)
```

### Famous CNN Architectures

#### 1. **LeNet-5 (1998)** - The Pioneer
```python
# First successful CNN (digit recognition)
model = Sequential([
    Conv2D(6, 5, activation='tanh', input_shape=(28, 28, 1)),
    MaxPooling2D(2),
    Conv2D(16, 5, activation='tanh'),
    MaxPooling2D(2),
    Flatten(),
    Dense(120, activation='tanh'),
    Dense(84, activation='tanh'),
    Dense(10, activation='softmax')
])

# Historic significance: Proved CNNs work!
```

#### 2. **AlexNet (2012)** - The Game Changer
```python
# Won ImageNet 2012, started deep learning revolution
# Key innovations:
# - ReLU activation (faster training)
# - Dropout (prevent overfitting)
# - Data augmentation
# - GPU training

# 8 layers, 60M parameters
# Top-5 error: 15.3% (vs 26% previous best!)
```

#### 3. **VGG16/VGG19 (2014)** - Deep and Simple
```python
from keras.applications import VGG16

# Very simple architecture: Only 3x3 conv + 2x2 pool
# Repeated many times (16-19 layers)

model = VGG16(
    weights='imagenet',      # Pre-trained on ImageNet
    include_top=True,        # Include classification layer
    input_shape=(224, 224, 3)
)

# Pros: Simple, works well, good for transfer learning
# Cons: 138M parameters (huge!), slow
```

#### 4. **ResNet (2015)** - Skip Connections
```python
from keras.applications import ResNet50

# Key innovation: Skip connections (residual learning)
# Allows training very deep networks (50-152 layers!)

model = ResNet50(
    weights='imagenet',
    include_top=True,
    input_shape=(224, 224, 3)
)

# How skip connections work:
# Input → Conv → Conv → Add(Input) → Output
#   ↓________________________↑
#        (Skip connection)

# Benefits: Solves vanishing gradient problem
# Can train 100+ layer networks!
```

#### 5. **MobileNet (2017)** - Efficient for Mobile
```python
from keras.applications import MobileNetV2

# Designed for smartphones and embedded devices
# Key: Depthwise separable convolutions (fewer parameters)

model = MobileNetV2(
    weights='imagenet',
    include_top=True,
    input_shape=(224, 224, 3),
    alpha=1.0  # Width multiplier (0.5 for smaller model)
)

# Pros: Fast, small, runs on phones!
# Use when: Mobile deployment, edge devices
```

#### 6. **EfficientNet (2019)** - State of the Art
```python
from keras.applications import EfficientNetB0

# Balanced scaling of depth, width, and resolution
# Best accuracy per parameter

model = EfficientNetB0(
    weights='imagenet',
    include_top=True,
    input_shape=(224, 224, 3)
)

# Variants: B0 (5M params) to B7 (66M params)
# Use when: Want best accuracy with reasonable size
```

---

## 🔄 Transfer Learning (Your Secret Weapon!)

### Why Transfer Learning?

```
Training from scratch:
- Need 100,000+ images
- Train for days/weeks
- Expensive GPU time
- May not work well

Transfer Learning:
- Need only 100-1,000 images
- Train in hours
- Use free Google Colab
- Often better results!
```

### How Transfer Learning Works

```
Pre-trained Model (Trained on ImageNet: 1.2M images, 1000 classes)
    ↓
Learned features:
- Layer 1: Edges, corners
- Layer 2: Textures, simple shapes
- Layer 3: Complex patterns
- Layer 4: Object parts
- Layer 5: Specific to ImageNet classes ← REPLACE THIS!

Your Custom Dataset (Cat vs Dog: 2000 images, 2 classes)
    ↓
Keep layers 1-4 (general features)
Replace layer 5 with your classes
Train only layer 5 (fast!)
```

### Implementation (Step-by-Step)

```python
from keras.applications import VGG16
from keras.models import Model
from keras.layers import Dense, GlobalAveragePooling2D, Dropout

# Step 1: Load pre-trained model (without top layer)
base_model = VGG16(
    weights='imagenet',
    include_top=False,  # Remove classification layer
    input_shape=(224, 224, 3)
)

# Step 2: Freeze base model (don't train these layers)
base_model.trainable = False

# Step 3: Add your custom layers
x = base_model.output
x = GlobalAveragePooling2D()(x)
x = Dense(256, activation='relu')(x)
x = Dropout(0.5)(x)
predictions = Dense(2, activation='softmax')(x)  # Your classes

# Step 4: Create final model
model = Model(inputs=base_model.input, outputs=predictions)

# Step 5: Compile
model.compile(
    optimizer='adam',
    loss='categorical_crossentropy',
    metrics=['accuracy']
)

# Step 6: Train (only custom layers)
history = model.fit(
    train_generator,
    epochs=10,
    validation_data=val_generator
)

# Step 7: Fine-tuning (optional but recommended)
# Unfreeze last few layers of base model
base_model.trainable = True

# Freeze all except last 4 layers
for layer in base_model.layers[:-4]:
    layer.trainable = False

# Recompile with lower learning rate
model.compile(
    optimizer=keras.optimizers.Adam(1e-5),  # Lower LR!
    loss='categorical_crossentropy',
    metrics=['accuracy']
)

# Continue training
history_fine = model.fit(
    train_generator,
    epochs=10,
    validation_data=val_generator
)

# Now you have a custom, accurate model! 🎉
```

### Transfer Learning Best Practices

```python
# 1. Choose right model for your task
# Small dataset, limited compute: MobileNet
# Good accuracy, reasonable size: ResNet50
# Best accuracy, have compute: EfficientNet

# 2. Match input size
# Most models: 224x224
# Inception: 299x299
# EfficientNet: Varies (B0: 224, B7: 600)

# 3. Use appropriate preprocessing
from keras.applications.vgg16 import preprocess_input
# Each model has its own preprocessing!

# 4. Start with frozen base
# Train custom layers first
# Then fine-tune if needed

# 5. Use lower learning rate for fine-tuning
initial_train_lr = 1e-3
fine_tune_lr = 1e-5  # 100x smaller!

# 6. Data augmentation still helps!
# Even with transfer learning, augment your data
```

---

## 🎯 Object Detection

### Classification vs Detection

```
Classification:
Input: Image
Output: "Dog" (one label)
Question: What is in the image?

Object Detection:
Input: Image
Output: [
    {class: "Dog", bbox: [10, 20, 100, 150], confidence: 0.95},
    {class: "Cat", bbox: [120, 30, 200, 160], confidence: 0.89},
    {class: "Person", bbox: [50, 10, 180, 200], confidence: 0.92}
]
Question: What and WHERE are the objects?
```

### Popular Object Detection Algorithms

#### 1. **YOLO (You Only Look Once)** - Fast!

```python
# Real-time object detection (30+ FPS!)
# Single-stage detector: One pass through network

# Using YOLOv5 (easiest to use)
import torch

# Load model
model = torch.hub.load('ultralytics/yolov5', 'yolov5s')

# Detect objects
results = model('image.jpg')

# Show results
results.show()

# Get detections
detections = results.pandas().xyxy[0]
print(detections)
#   xmin  ymin  xmax  ymax  confidence  class  name
# 0  100   150   300   400      0.95      16   dog
# 1  400   200   600   500      0.89       7   cat

# Use when: Real-time detection, speed matters
# Examples: Video surveillance, autonomous vehicles
```

#### 2. **Faster R-CNN** - Accurate!

```python
# Two-stage detector: Region proposals → Classification
# Slower but more accurate

from torchvision.models.detection import fasterrcnn_resnet50_fpn

# Load model
model = fasterrcnn_resnet50_fpn(pretrained=True)
model.eval()

# Prepare image
import torchvision.transforms as T
transform = T.Compose([T.ToTensor()])
img_tensor = transform(img)

# Detect
with torch.no_grad():
    predictions = model([img_tensor])

# Get results
boxes = predictions[0]['boxes']
labels = predictions[0]['labels']
scores = predictions[0]['scores']

# Use when: Accuracy more important than speed
# Examples: Medical imaging, quality inspection
```

#### 3. **SSD (Single Shot Detector)** - Balanced

```python
# Balanced speed and accuracy
# Good for embedded devices

from torchvision.models.detection import ssd300_vgg16

model = ssd300_vgg16(pretrained=True)
model.eval()

# Use when: Need balance of speed and accuracy
```

### Building Custom Object Detector

```python
# Example: Detect custom objects (e.g., products)

# Step 1: Prepare dataset
# Use LabelImg tool to annotate images
# Creates XML files with bounding boxes

# Step 2: Train YOLO
# Create data.yaml:
"""
train: path/to/train/images
val: path/to/val/images
nc: 3  # number of classes
names: ['product1', 'product2', 'product3']
"""

# Step 3: Train
!python train.py --img 640 --batch 16 --epochs 100 --data data.yaml --weights yolov5s.pt

# Step 4: Evaluate
!python val.py --weights runs/train/exp/weights/best.pt --data data.yaml

# Step 5: Use for inference
model = torch.hub.load('ultralytics/yolov5', 'custom', path='best.pt')
results = model('new_image.jpg')
```

---

## 🎨 Image Segmentation

### Types of Segmentation

#### 1. **Semantic Segmentation**
```
Label every pixel with class
Same class objects = same label

Example: Street scene
- All cars → Red
- All roads → Gray
- All trees → Green

Don't distinguish between individual objects
```

#### 2. **Instance Segmentation**
```
Label every pixel + distinguish instances
Same class different objects = different labels

Example: Street scene
- Car 1 → Red
- Car 2 → Blue
- Car 3 → Yellow

Each car gets unique label
```

### U-Net Architecture (Medical Imaging)

```python
from keras.models import Model
from keras.layers import Input, Conv2D, MaxPooling2D, UpSampling2D, concatenate

def unet(input_size=(256, 256, 1)):
    inputs = Input(input_size)
    
    # Encoder (Downsampling)
    conv1 = Conv2D(64, 3, activation='relu', padding='same')(inputs)
    conv1 = Conv2D(64, 3, activation='relu', padding='same')(conv1)
    pool1 = MaxPooling2D(pool_size=(2, 2))(conv1)
    
    conv2 = Conv2D(128, 3, activation='relu', padding='same')(pool1)
    conv2 = Conv2D(128, 3, activation='relu', padding='same')(conv2)
    pool2 = MaxPooling2D(pool_size=(2, 2))(conv2)
    
    # Middle
    conv3 = Conv2D(256, 3, activation='relu', padding='same')(pool2)
    conv3 = Conv2D(256, 3, activation='relu', padding='same')(conv3)
    
    # Decoder (Upsampling)
    up1 = UpSampling2D(size=(2, 2))(conv3)
    up1 = concatenate([up1, conv2])  # Skip connection!
    conv4 = Conv2D(128, 3, activation='relu', padding='same')(up1)
    conv4 = Conv2D(128, 3, activation='relu', padding='same')(conv4)
    
    up2 = UpSampling2D(size=(2, 2))(conv4)
    up2 = concatenate([up2, conv1])  # Skip connection!
    conv5 = Conv2D(64, 3, activation='relu', padding='same')(up2)
    conv5 = Conv2D(64, 3, activation='relu', padding='same')(conv5)
    
    # Output
    outputs = Conv2D(1, 1, activation='sigmoid')(conv5)
    
    model = Model(inputs=inputs, outputs=outputs)
    return model

# Use for medical image segmentation
model = unet()
model.compile(optimizer='adam', loss='binary_crossentropy', metrics=['accuracy'])
```

### Mask R-CNN (Instance Segmentation)

```python
# State-of-the-art instance segmentation
import detectron2
from detectron2.engine import DefaultPredictor
from detectron2.config import get_cfg
from detectron2 import model_zoo

# Setup
cfg = get_cfg()
cfg.merge_from_file(model_zoo.get_config_file("COCO-InstanceSegmentation/mask_rcnn_R_50_FPN_3x.yaml"))
cfg.MODEL.WEIGHTS = model_zoo.get_checkpoint_url("COCO-InstanceSegmentation/mask_rcnn_R_50_FPN_3x.yaml")
cfg.MODEL.ROI_HEADS.SCORE_THRESH_TEST = 0.5

# Predictor
predictor = DefaultPredictor(cfg)

# Predict
outputs = predictor(img)

# Visualize
from detectron2.utils.visualizer import Visualizer
v = Visualizer(img[:, :, ::-1])
out = v.draw_instance_predictions(outputs["instances"].to("cpu"))
plt.imshow(out.get_image())
plt.show()
```

---

## 😊 Face Recognition

### Face Detection vs Recognition

```
Face Detection:
Input: Image
Output: Bounding boxes around faces
"There are 3 faces in this image"

Face Recognition:
Input: Image
Output: Identity of each face
"Person 1 is Alice, Person 2 is Bob"
```

### Face Detection (MTCNN)

```python
from mtcnn import MTCNN
import cv2

# Initialize detector
detector = MTCNN()

# Load image
img = cv2.imread('group_photo.jpg')
img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

# Detect faces
faces = detector.detect_faces(img_rgb)

# Draw bounding boxes
for face in faces:
    x, y, w, h = face['box']
    confidence = face['confidence']
    
    cv2.rectangle(img, (x, y), (x+w, y+h), (0, 255, 0), 2)
    cv2.putText(img, f'{confidence:.2f}', (x, y-10),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)

plt.imshow(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
plt.show()
```

### Face Recognition (DeepFace)

```python
from deepface import DeepFace

# Compare two faces
result = DeepFace.verify("img1.jpg", "img2.jpg")
print(f"Same person: {result['verified']}")
print(f"Distance: {result['distance']}")

# Find face in database
dfs = DeepFace.find("target.jpg", db_path="database/")
print(dfs)

# Analyze face
analysis = DeepFace.analyze("person.jpg", actions=['age', 'gender', 'emotion', 'race'])
print(f"Age: {analysis['age']}")
print(f"Gender: {analysis['gender']}")
print(f"Emotion: {analysis['dominant_emotion']}")
```

### Building Face Recognition System

```python
import face_recognition
import numpy as np

# Step 1: Load and encode known faces
known_faces = []
known_names = []

# Encode Alice
alice_img = face_recognition.load_image_file("alice.jpg")
alice_encoding = face_recognition.face_encodings(alice_img)[0]
known_faces.append(alice_encoding)
known_names.append("Alice")

# Encode Bob
bob_img = face_recognition.load_image_file("bob.jpg")
bob_encoding = face_recognition.face_encodings(bob_img)[0]
known_faces.append(bob_encoding)
known_names.append("Bob")

# Step 2: Recognize faces in new image
unknown_img = face_recognition.load_image_file("group.jpg")
unknown_encodings = face_recognition.face_encodings(unknown_img)
unknown_locations = face_recognition.face_locations(unknown_img)

# Step 3: Compare and identify
for encoding, location in zip(unknown_encodings, unknown_locations):
    matches = face_recognition.compare_faces(known_faces, encoding)
    distances = face_recognition.face_distance(known_faces, encoding)
    
    best_match_idx = np.argmin(distances)
    
    if matches[best_match_idx]:
        name = known_names[best_match_idx]
        confidence = 1 - distances[best_match_idx]
    else:
        name = "Unknown"
        confidence = 0
    
    # Draw results
    top, right, bottom, left = location
    cv2.rectangle(unknown_img, (left, top), (right, bottom), (0, 255, 0), 2)
    cv2.putText(unknown_img, f"{name} ({confidence:.2f})", 
                (left, top-10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)

plt.imshow(unknown_img)
plt.show()
```

---

## 🚀 Practical Projects

### Project 1: Image Classification API

```python
from flask import Flask, request, jsonify
from keras.models import load_model
from keras.applications.resnet50 import preprocess_input, decode_predictions
import numpy as np
from PIL import Image

app = Flask(__name__)
model = load_model('my_model.h5')

@app.route('/predict', methods=['POST'])
def predict():
    if 'file' not in request.files:
        return jsonify({'error': 'No file'}), 400
    
    file = request.files['file']
    img = Image.open(file.stream)
    img = img.resize((224, 224))
    img_array = np.array(img)
    img_array = preprocess_input(img_array[np.newaxis, ...])
    
    predictions = model.predict(img_array)
    top_predictions = decode_predictions(predictions, top=3)[0]
    
    results = [
        {'class': pred[1], 'probability': float(pred[2])}
        for pred in top_predictions
    ]
    
    return jsonify(results)

if __name__ == '__main__':
    app.run(debug=True)
```

### Project 2: Real-Time Object Detection

```python
import cv2
import torch

# Load YOLO model
model = torch.hub.load('ultralytics/yolov5', 'yolov5s')

# Open webcam
cap = cv2.VideoCapture(0)

while True:
    ret, frame = cap.read()
    if not ret:
        break
    
    # Detect objects
    results = model(frame)
    
    # Render results
    frame = np.squeeze(results.render())
    
    # Display
    cv2.imshow('Object Detection', frame)
    
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
```

### Project 3: Custom Image Classifier

```python
# Complete pipeline from data to deployment

# 1. Organize data
"""
data/
├── train/
│   ├── class1/
│   ├── class2/
│   └── class3/
└── val/
    ├── class1/
    ├── class2/
    └── class3/
"""

# 2. Create generators
from keras.preprocessing.image import ImageDataGenerator

train_datagen = ImageDataGenerator(
    rescale=1./255,
    rotation_range=20,
    horizontal_flip=True,
    validation_split=0.2
)

train_generator = train_datagen.flow_from_directory(
    'data/train',
    target_size=(224, 224),
    batch_size=32,
    class_mode='categorical'
)

# 3. Transfer learning
base_model = VGG16(weights='imagenet', include_top=False, input_shape=(224, 224, 3))
base_model.trainable = False

model = Sequential([
    base_model,
    GlobalAveragePooling2D(),
    Dense(256, activation='relu'),
    Dropout(0.5),
    Dense(3, activation='softmax')
])

# 4. Train
model.compile(optimizer='adam', loss='categorical_crossentropy', metrics=['accuracy'])
history = model.fit(train_generator, epochs=20)

# 5. Save
model.save('classifier.h5')

# 6. Deploy (Streamlit app)
import streamlit as st

st.title("Image Classifier")
uploaded_file = st.file_uploader("Choose an image", type=['jpg', 'png'])

if uploaded_file:
    img = Image.open(uploaded_file)
    st.image(img)
    
    img = img.resize((224, 224))
    img_array = np.array(img) / 255.0
    img_array = img_array[np.newaxis, ...]
    
    prediction = model.predict(img_array)
    class_idx = np.argmax(prediction)
    classes = ['class1', 'class2', 'class3']
    
    st.write(f"Prediction: {classes[class_idx]}")
    st.write(f"Confidence: {prediction[0][class_idx]:.2%}")
```

---

## 🔬 Advanced Topics

### GANs (Generative Adversarial Networks)

```python
# Generate realistic images from noise!

# Generator: Creates fake images
# Discriminator: Distinguishes real from fake
# Training: They compete until generator wins

from keras.layers import Dense, Reshape, Flatten
from keras.models import Sequential

# Generator
generator = Sequential([
    Dense(128, activation='relu', input_dim=100),
    Dense(256, activation='relu'),
    Dense(512, activation='relu'),
    Dense(784, activation='tanh'),
    Reshape((28, 28, 1))
])

# Discriminator
discriminator = Sequential([
    Flatten(input_shape=(28, 28, 1)),
    Dense(512, activation='relu'),
    Dense(256, activation='relu'),
    Dense(1, activation='sigmoid')
])

# Applications:
# - Image generation (faces, art)
# - Style transfer
# - Image super-resolution
# - Data augmentation
```

### Image Captioning

```python
# CNN (see image) + RNN (generate text) = Describe image!

from keras.applications import VGG16
from keras.layers import LSTM, Embedding, Dense

# Image encoder (CNN)
image_model = VGG16(weights='imagenet', include_top=False)

# Caption decoder (RNN)
caption_input = Input(shape=(max_length,))
embedding = Embedding(vocab_size, 256)(caption_input)
lstm1 = LSTM(256)(embedding)

# Combine
combined = concatenate([image_features, lstm1])
output = Dense(vocab_size, activation='softmax')(combined)

# Example output:
# "A dog playing in the park"
```

### Neural Style Transfer

```python
# Apply artistic style to photos
# Make your photo look like Van Gogh painting!

import tensorflow as tf

content_img = load_image('photo.jpg')
style_img = load_image('starry_night.jpg')

# Use VGG19 layers
style_layers = ['block1_conv1', 'block2_conv1', 'block3_conv1']
content_layers = ['block5_conv2']

# Optimize to match:
# - Content from photo
# - Style from artwork

stylized_img = run_style_transfer(content_img, style_img)
```

---

## 📚 Resources for Learning More

**Courses:**
- Stanford CS231n (Convolutional Neural Networks)
- fast.ai Practical Deep Learning for Coders
- Coursera: Deep Learning Specialization

**Books:**
- "Deep Learning for Computer Vision" - Rajalingappaa Shanmugamani
- "Programming Computer Vision with Python" - Jan Erik Solem

**Datasets:**
- ImageNet
- COCO (Common Objects in Context)
- Open Images Dataset
- Kaggle Competitions

**Tools:**
- Labelbox/LabelImg (Annotation)
- Roboflow (Dataset management)
- Weights & Biases (Experiment tracking)

---

**You now have comprehensive knowledge of Computer Vision! 🎉**

Next: [Natural Language Processing →](02-nlp.md)
