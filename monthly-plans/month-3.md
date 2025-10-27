# 🎯 Month 3: Deep Learning & Neural Networks

> **Goal:** Master neural networks and deep learning  
> **Time:** 4 weeks | ~3-4 hours/day  
> **Outcome:** Build AI applications using modern frameworks

---

## 📖 Week 9: Neural Networks Fundamentals

### Day 57-58: How Neural Networks Work
**Real-world example:** How your brain recognizes faces

```
Your brain:
👀 Eyes see shape → 🧠 Brain processes → 😊 "That's mom!"

Neural Network:
📷 Input pixels → 🔢 Hidden layers → 🏷️ "Dog" or "Cat"
```

**Visual explanation:**
```
Input Layer → Hidden Layers → Output Layer
   [👁️]   →   [🧠🧠🧠]   →    [🏷️]
   (784)  →   (128, 64)  →     (10)
```

```python
from tensorflow import keras
from keras.models import Sequential
from keras.layers import Dense

# Build simple neural network
model = Sequential([
    Dense(128, activation='relu', input_shape=(784,)),  # Hidden layer 1
    Dense(64, activation='relu'),                        # Hidden layer 2
    Dense(10, activation='softmax')                      # Output layer
])

model.compile(
    optimizer='adam',
    loss='categorical_crossentropy',
    metrics=['accuracy']
)

# Train
model.fit(X_train, y_train, epochs=10, batch_size=32)
```

**Learn:**
- Neurons and layers
- Activation functions (ReLU, Sigmoid, Softmax)
- Forward propagation
- Backpropagation (briefly)

**Practice:**
- Build handwritten digit recognizer (MNIST)
- Experiment with different layer sizes

---

### Day 59-60: Activation Functions & Loss Functions
**Real-world example:** Light switches and volume knobs

```
ReLU (Light switch):
- Input < 0 → Output = 0 (OFF)
- Input > 0 → Output = Input (ON)

Sigmoid (Volume knob):
- Converts any number to 0-1 range
- Like a probability

Softmax (Multiple choice):
- Pick ONE option from many
- "Is it: Dog, Cat, or Bird?"
```

**Visual comparison:**
```python
import numpy as np
import matplotlib.pyplot as plt

x = np.linspace(-5, 5, 100)

# ReLU
relu = np.maximum(0, x)

# Sigmoid
sigmoid = 1 / (1 + np.exp(-x))

# Tanh
tanh = np.tanh(x)

# Plot all
fig, axes = plt.subplots(1, 3, figsize=(15, 4))
axes[0].plot(x, relu); axes[0].set_title('ReLU')
axes[1].plot(x, sigmoid); axes[1].set_title('Sigmoid')
axes[2].plot(x, tanh); axes[2].set_title('Tanh')
plt.show()
```

**Learn:**
- When to use each activation
- Binary vs Categorical Cross-Entropy
- Mean Squared Error (MSE)

**Practice:**
- Compare different activations
- Understand loss curves

---

### Day 61-62: Training Neural Networks
**Real-world example:** Learning to play piano

```
🎹 Learning piano:
1. Try playing → Make mistakes
2. Teacher corrects → You adjust
3. Practice more → Get better
4. Repeat 1000 times → Master it!

Neural Network:
1. Make predictions → Calculate error
2. Backpropagation → Adjust weights
3. Train more epochs → Improve accuracy
4. Repeat until good enough!
```

```python
# Training visualization
history = model.fit(
    X_train, y_train,
    validation_split=0.2,
    epochs=50,
    batch_size=32,
    verbose=1
)

# Plot training progress
plt.plot(history.history['accuracy'], label='Training')
plt.plot(history.history['val_accuracy'], label='Validation')
plt.xlabel('Epoch')
plt.ylabel('Accuracy')
plt.legend()
plt.title('Model Learning Over Time')
plt.show()
```

**Learn:**
- Epochs, batches, iterations
- Learning rate
- Overfitting vs Underfitting
- Early stopping

**Practice:**
- Train model and plot learning curves
- Prevent overfitting

---

### Day 63: Week 9 Revision
**Build from scratch:**
- Create neural network for any classification task
- Explain each component to someone

---

## 📖 Week 10: Convolutional Neural Networks (CNNs)

### Day 64-65: Understanding CNNs
**Real-world example:** How Instagram filters work

```
Regular NN: Looks at every pixel individually
CNN: Looks at PATTERNS in groups of pixels

Finding cat in image:
🔍 Layer 1: Detects edges
🔍 Layer 2: Detects shapes (circles, triangles)
🔍 Layer 3: Detects body parts (ears, whiskers)
🔍 Layer 4: Recognizes "CAT!"
```

```python
from keras.layers import Conv2D, MaxPooling2D, Flatten

model = Sequential([
    # Convolution: Find patterns
    Conv2D(32, (3,3), activation='relu', input_shape=(64, 64, 3)),
    MaxPooling2D(2, 2),
    
    # More convolutions
    Conv2D(64, (3,3), activation='relu'),
    MaxPooling2D(2, 2),
    
    # Flatten and classify
    Flatten(),
    Dense(128, activation='relu'),
    Dense(10, activation='softmax')
])
```

**Learn:**
- Convolutional layers
- Pooling layers
- Filters/Kernels
- Feature maps

**Practice:**
- Build image classifier
- Visualize filters

---

### Day 66-67: Transfer Learning
**Real-world example:** Learning to drive a truck after driving a car

```
You already know:
✅ Steering wheel
✅ Pedals
✅ Traffic rules

You just need to learn:
🆕 Larger vehicle handling
🆕 Different turning radius

Transfer Learning:
Use pre-trained model (knows general features)
+ Fine-tune for YOUR specific task
= Faster training + Better accuracy!
```

```python
from keras.applications import VGG16
from keras.layers import Dense, GlobalAveragePooling2D

# Load pre-trained model (trained on 1M images!)
base_model = VGG16(
    weights='imagenet',
    include_top=False,
    input_shape=(224, 224, 3)
)

# Freeze base layers
base_model.trainable = False

# Add your custom layers
model = Sequential([
    base_model,
    GlobalAveragePooling2D(),
    Dense(256, activation='relu'),
    Dense(2, activation='softmax')  # Dog vs Cat
])

model.compile(optimizer='adam', 
              loss='categorical_crossentropy',
              metrics=['accuracy'])
```

**Popular pre-trained models:**
- VGG16/VGG19
- ResNet50
- MobileNet (for phones!)
- EfficientNet

**Learn:**
- Why transfer learning works
- Fine-tuning strategies
- When to freeze layers

**Mini-Project:** Build custom image classifier in 30 minutes!

---

### Day 68-69: Data Augmentation
**Real-world example:** Learning to recognize friends in different situations

```
You can recognize your friend:
✅ In bright light or dark room
✅ From left side or right side
✅ Close up or far away
✅ With hat or without hat

Data Augmentation = Create variations of images
```

```python
from keras.preprocessing.image import ImageDataGenerator

datagen = ImageDataGenerator(
    rotation_range=40,        # Rotate up to 40 degrees
    width_shift_range=0.2,    # Shift left/right
    height_shift_range=0.2,   # Shift up/down
    shear_range=0.2,          # Shear transformation
    zoom_range=0.2,           # Zoom in/out
    horizontal_flip=True,     # Flip horizontally
    fill_mode='nearest'
)

# Generate augmented images during training
train_generator = datagen.flow_from_directory(
    'train_data/',
    target_size=(224, 224),
    batch_size=32,
    class_mode='categorical'
)

model.fit(train_generator, epochs=50)
```

**Learn:**
- Why augmentation prevents overfitting
- Types of augmentations
- Balance in augmentation

**Practice:**
- Apply to your image dataset
- See accuracy improvement

---

### Day 70: Week 10 Revision
**Practical challenge:**
- Build image classifier with <1000 images
- Use transfer learning + augmentation
- Achieve >90% accuracy

---

## 📖 Week 11: Recurrent Neural Networks & NLP

### Day 71-72: Introduction to RNNs
**Real-world example:** Autocomplete/Predictive text

```
You type: "I am going to the..."
Phone suggests: "store", "park", "beach"

RNN remembers previous words to predict next word!

Regular NN: Looks at one word
RNN: Remembers whole sentence
```

```python
from keras.layers import LSTM, Embedding

# Text generation model
model = Sequential([
    Embedding(vocab_size, 128),
    LSTM(256, return_sequences=True),
    LSTM(256),
    Dense(vocab_size, activation='softmax')
])

# Can predict next word given previous words
```

**Real applications:**
- Chatbots (ChatGPT!)
- Translation (Google Translate)
- Siri/Alexa
- Sentiment analysis

**Learn:**
- Sequential data
- LSTM vs GRU
- Memory in networks

---

### Day 73-74: Natural Language Processing (NLP) Basics
**Real-world example:** Understanding movie reviews

```
Review 1: "This movie was AMAZING! Best ever!" 
→ Sentiment: 😃 POSITIVE

Review 2: "Terrible waste of time. So boring."
→ Sentiment: 😠 NEGATIVE

Review 3: "It was okay, not great not bad."
→ Sentiment: 😐 NEUTRAL
```

```python
from keras.preprocessing.text import Tokenizer
from keras.preprocessing.sequence import pad_sequences

# Sample reviews
reviews = [
    "I loved this movie",
    "Terrible film, hated it",
    "Best movie ever made"
]
labels = [1, 0, 1]  # 1=positive, 0=negative

# Convert text to numbers
tokenizer = Tokenizer(num_words=1000)
tokenizer.fit_on_texts(reviews)
sequences = tokenizer.texts_to_sequences(reviews)

# Pad to same length
X = pad_sequences(sequences, maxlen=10)

# Build model
model = Sequential([
    Embedding(1000, 32, input_length=10),
    LSTM(64),
    Dense(1, activation='sigmoid')
])

model.compile(optimizer='adam', loss='binary_crossentropy', metrics=['accuracy'])
model.fit(X, labels, epochs=10)
```

**Learn:**
- Tokenization
- Word embeddings
- Sentiment analysis
- Text classification

**Mini-Project:** Twitter sentiment analyzer

---

### Day 75-76: Working with Transformers (Hugging Face)
**Real-world example:** ChatGPT, BERT, GPT-4

```
Old RNN: Reads word by word → Slow
Transformer: Reads all words at once → Fast!

Like reading a book:
RNN: One word at a time
Transformer: Whole page at once!
```

```python
from transformers import pipeline

# Sentiment analysis (pre-trained!)
classifier = pipeline('sentiment-analysis')
result = classifier("I love this AI course!")
print(result)  # [{'label': 'POSITIVE', 'score': 0.9998}]

# Text generation
generator = pipeline('text-generation', model='gpt2')
text = generator("Once upon a time", max_length=50)
print(text)

# Question answering
qa = pipeline('question-answering')
result = qa(
    question="What is AI?",
    context="AI stands for Artificial Intelligence..."
)
print(result)
```

**Learn:**
- What are transformers
- Using Hugging Face library
- Pre-trained models
- Fine-tuning

**Mini-Project:** Build chatbot with GPT-2

---

### Day 77: Week 11 Revision
**Challenge:**
- Build sentiment analyzer
- Compare RNN vs Transformer
- Deploy as web app

---

## 📖 Week 12: Portfolio Project #3

### Day 78-84: Build AI Chatbot

**Project: Customer Service Chatbot**

**Real-world scenario:** E-commerce website needs automated support

**Features:**
- Answer FAQs
- Provide product info
- Handle complaints
- Natural conversation

**Tech stack:**
```
Frontend: Simple HTML/CSS/JS
Backend: Flask
Model: Fine-tuned GPT-2 or BERT
Database: SQLite (conversation history)
```

**Your deliverable:**
```
📁 ai-chatbot/
├── 📄 train_model.py
├── 📄 app.py
├── 📄 chatbot.py
├── 📁 templates/
│   └── 📄 chat.html
├── 📁 static/
│   ├── 📄 style.css
│   └── 📄 script.js
├── 📄 requirements.txt
└── 📄 README.md (with demo video!)
```

**Day-by-day breakdown:**
- **Day 78-79:** Collect/prepare training data
- **Day 80-81:** Fine-tune model
- **Day 82-83:** Build web interface
- **Day 84:** Test, document, deploy

**Skills demonstrated:**
- NLP
- Model fine-tuning
- Full-stack development
- User experience

---

## 🎯 Month 3 Complete!

**Your portfolio now has:**
1. ✅ Customer Churn Predictor (ML)
2. ✅ Image Classifier (Computer Vision)
3. ✅ AI Chatbot (NLP)

**Skills mastered:**
- ✅ Neural Networks
- ✅ CNNs for Computer Vision
- ✅ RNNs/Transformers for NLP
- ✅ Transfer Learning
- ✅ Model deployment

**Month 3 Achievement:** You're a Deep Learning engineer! 🚀

---

**Next:** [Month 4 - Final Projects & Interview Prep →](month-4.md)
