# 🎯 Quick Reference Cheat Sheets

> One-page references for when you forget

---

## 🐍 Python for AI

### NumPy Essentials
```python
import numpy as np

# Create arrays
arr = np.array([1, 2, 3, 4, 5])
arr_2d = np.array([[1, 2], [3, 4]])
zeros = np.zeros((3, 3))
ones = np.ones((2, 4))
range_arr = np.arange(0, 10, 2)  # [0, 2, 4, 6, 8]

# Array operations
arr.shape           # (5,)
arr.mean()          # 3.0
arr.sum()           # 15
arr.max()           # 5
arr.min()           # 1
arr.std()           # Standard deviation

# Indexing
arr[0]              # 1
arr[-1]             # 5
arr[1:4]            # [2, 3, 4]
arr_2d[0, 1]        # 2

# Math operations
arr + 10            # Add to all elements
arr * 2             # Multiply all
arr ** 2            # Square all
np.sqrt(arr)        # Square root
```

### Pandas Essentials
```python
import pandas as pd

# Create DataFrame
df = pd.DataFrame({
    'name': ['Alice', 'Bob', 'Charlie'],
    'age': [25, 30, 35],
    'salary': [50000, 60000, 70000]
})

# Read/Write data
df = pd.read_csv('data.csv')
df.to_csv('output.csv', index=False)

# Quick look
df.head()           # First 5 rows
df.tail()           # Last 5 rows
df.info()           # Data types & nulls
df.describe()       # Statistics

# Selection
df['age']           # One column
df[['name', 'age']] # Multiple columns
df[df['age'] > 25]  # Filtering
df.loc[0]           # Row by index
df.iloc[0]          # Row by position

# Operations
df['age'].mean()    # Average age
df['salary'].sum()  # Total salary
df.groupby('name').mean()  # Group by
df.sort_values('age')      # Sort

# Cleaning
df.isnull().sum()   # Count missing values
df.fillna(0)        # Fill missing with 0
df.dropna()         # Remove missing
df.drop_duplicates()# Remove duplicates
```

### Matplotlib Essentials
```python
import matplotlib.pyplot as plt

# Line plot
plt.plot(x, y)
plt.title('My Plot')
plt.xlabel('X axis')
plt.ylabel('Y axis')
plt.show()

# Bar plot
plt.bar(categories, values)
plt.show()

# Scatter plot
plt.scatter(x, y)
plt.show()

# Histogram
plt.hist(data, bins=20)
plt.show()

# Multiple subplots
fig, axes = plt.subplots(2, 2, figsize=(10, 8))
axes[0, 0].plot(x, y)
axes[0, 1].scatter(x, y)
```

---

## 🤖 Machine Learning

### scikit-learn Pattern
```python
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score

# 1. Split data
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# 2. Scale features (optional but recommended)
scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

# 3. Create model
model = LogisticRegression()

# 4. Train
model.fit(X_train, y_train)

# 5. Predict
y_pred = model.predict(X_test)

# 6. Evaluate
accuracy = accuracy_score(y_test, y_pred)
print(f"Accuracy: {accuracy:.2f}")
```

### Common Algorithms

```python
# REGRESSION
from sklearn.linear_model import LinearRegression
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor

model = LinearRegression()
model = DecisionTreeRegressor()
model = RandomForestRegressor(n_estimators=100)

# CLASSIFICATION
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC
from sklearn.naive_bayes import GaussianNB

model = LogisticRegression()
model = DecisionTreeClassifier()
model = RandomForestClassifier(n_estimators=100)
model = KNeighborsClassifier(n_neighbors=5)
model = SVC()
model = GaussianNB()

# CLUSTERING
from sklearn.cluster import KMeans
from sklearn.cluster import DBSCAN

model = KMeans(n_clusters=3)
model = DBSCAN(eps=0.5)

# All follow same pattern:
model.fit(X_train, y_train)  # Train
predictions = model.predict(X_test)  # Predict
```

### Evaluation Metrics

```python
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report
)

# Binary Classification
accuracy = accuracy_score(y_test, y_pred)
precision = precision_score(y_test, y_pred)
recall = recall_score(y_test, y_pred)
f1 = f1_score(y_test, y_pred)

# Confusion Matrix
cm = confusion_matrix(y_test, y_pred)
# [[TN, FP],
#  [FN, TP]]

# Full Report
print(classification_report(y_test, y_pred))

# Regression
from sklearn.metrics import mean_squared_error, r2_score
mse = mean_squared_error(y_test, y_pred)
r2 = r2_score(y_test, y_pred)
```

---

## 🧠 Deep Learning

### TensorFlow/Keras Essentials

```python
from tensorflow import keras
from keras.models import Sequential
from keras.layers import Dense, Dropout, Conv2D, MaxPooling2D, Flatten

# Basic Neural Network
model = Sequential([
    Dense(128, activation='relu', input_shape=(784,)),
    Dropout(0.2),
    Dense(64, activation='relu'),
    Dense(10, activation='softmax')
])

# Compile
model.compile(
    optimizer='adam',
    loss='categorical_crossentropy',
    metrics=['accuracy']
)

# Train
history = model.fit(
    X_train, y_train,
    epochs=10,
    batch_size=32,
    validation_split=0.2
)

# Predict
predictions = model.predict(X_test)

# CNN (for images)
model = Sequential([
    Conv2D(32, (3,3), activation='relu', input_shape=(64, 64, 3)),
    MaxPooling2D(2, 2),
    Conv2D(64, (3,3), activation='relu'),
    MaxPooling2D(2, 2),
    Flatten(),
    Dense(128, activation='relu'),
    Dense(10, activation='softmax')
])
```

### Common Activations
```python
# ReLU: max(0, x) → Hidden layers
activation='relu'

# Sigmoid: 0 to 1 → Binary classification output
activation='sigmoid'

# Softmax: Multi-class probabilities → Multi-class output
activation='softmax'

# Tanh: -1 to 1 → Alternative to ReLU
activation='tanh'
```

### Common Loss Functions
```python
# Binary classification (2 classes)
loss='binary_crossentropy'

# Multi-class classification (3+ classes)
loss='categorical_crossentropy'

# Regression
loss='mse'  # or 'mean_squared_error'
```

---

## 📊 Data Preprocessing

### Handling Missing Values
```python
# Check missing
df.isnull().sum()

# Remove rows with missing
df.dropna()

# Fill with mean
df['age'].fillna(df['age'].mean(), inplace=True)

# Fill with median
df['salary'].fillna(df['salary'].median(), inplace=True)

# Fill with mode (most common)
df['city'].fillna(df['city'].mode()[0], inplace=True)

# Forward fill
df.fillna(method='ffill')
```

### Encoding Categorical Variables
```python
# One-Hot Encoding
df_encoded = pd.get_dummies(df, columns=['category'])

# Label Encoding
from sklearn.preprocessing import LabelEncoder
le = LabelEncoder()
df['category_encoded'] = le.fit_transform(df['category'])
```

### Scaling Features
```python
from sklearn.preprocessing import StandardScaler, MinMaxScaler

# Standardization (mean=0, std=1)
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# Normalization (0 to 1)
scaler = MinMaxScaler()
X_scaled = scaler.fit_transform(X)
```

---

## 🎯 Quick Decision Guide

### Which Algorithm?

**Classification (Predicting categories):**
```
Small dataset (<10K) → Logistic Regression, KNN
Large dataset → Random Forest, Neural Network
Text data → Naive Bayes
Need interpretability → Decision Tree
Need high accuracy → Random Forest, XGBoost
```

**Regression (Predicting numbers):**
```
Linear relationship → Linear Regression
Non-linear → Decision Tree, Random Forest
Large dataset → Neural Network
```

**Clustering (Grouping):**
```
Know # of groups → K-Means
Don't know # of groups → DBSCAN
Hierarchical groups → Agglomerative Clustering
```

### Which Evaluation Metric?

**Classification:**
```
Balanced dataset → Accuracy
Imbalanced dataset → F1-score
Medical diagnosis (catch all positives) → Recall
Spam detection (avoid false alarms) → Precision
```

**Regression:**
```
Want interpretable error → MAE
Penalize large errors → MSE, RMSE
Comparing models → R² score
```

---

## 🐛 Common Errors & Fixes

### Error: "ValueError: could not convert string to float"
```python
# Fix: Encode categorical variables
df = pd.get_dummies(df, columns=['category'])
```

### Error: "MemoryError"
```python
# Fix: Use smaller batch size or less data
model.fit(X, y, batch_size=16)  # instead of 128
```

### Error: Model underfitting (low accuracy)
```python
# Fix:
# 1. More complex model
# 2. More features
# 3. Train longer (more epochs)
# 4. Better feature engineering
```

### Error: Model overfitting (train good, test bad)
```python
# Fix:
# 1. More training data
# 2. Simpler model
# 3. Add dropout
# 4. Early stopping
# 5. Regularization (L1/L2)
```

---

## 💡 Pro Tips

### Always Do This:
```python
# 1. Check data first
df.head()
df.info()
df.describe()

# 2. Check for missing values
df.isnull().sum()

# 3. Visualize
import seaborn as sns
sns.pairplot(df)

# 4. Split before scaling
X_train, X_test = train_test_split(X, y)
scaler.fit(X_train)  # Only fit on train!
X_train = scaler.transform(X_train)
X_test = scaler.transform(X_test)

# 5. Start simple
# Try Logistic Regression before Deep Learning
# Can always add complexity later
```

### Never Do This:
```python
# ❌ Don't scale before split (data leakage!)
X_scaled = scaler.fit_transform(X)
X_train, X_test = train_test_split(X_scaled, y)

# ❌ Don't fit scaler on test set
scaler.fit(X_test)  # NO!

# ❌ Don't train on all data
model.fit(X, y)  # Where's your test set?

# ❌ Don't trust one metric
# Use multiple: accuracy, precision, recall, F1
```

---

## 🔗 Quick Links Reference

```
Documentation:
- NumPy: numpy.org/doc
- Pandas: pandas.pydata.org/docs
- scikit-learn: scikit-learn.org
- TensorFlow: tensorflow.org/api_docs
- Keras: keras.io

Practice:
- Kaggle: kaggle.com
- LeetCode: leetcode.com
- HackerRank: hackerrank.com

Help:
- Stack Overflow: stackoverflow.com
- Reddit: r/learnmachinelearning
- ChatGPT: chat.openai.com
```

---

**Print this out and keep it next to your desk! 📌**
