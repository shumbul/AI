# 🎯 Month 2: Machine Learning Mastery

> **Goal:** Master ML algorithms and evaluation techniques  
> **Time:** 4 weeks | ~3-4 hours/day  
> **Outcome:** Build a complete ML pipeline + Portfolio Project #2

---

## 📖 Week 5: Model Evaluation & Optimization

### Day 29-30: Train-Test Split & Cross-Validation
**Real-world example:** Testing a student before the final exam

```python
from sklearn.model_selection import train_test_split

# Imagine: preparing for an exam
# Study material = 100 questions
# You practice on 80, test yourself on 20

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Train on 80% data
model.fit(X_train, y_train)

# Test on unseen 20%
score = model.score(X_test, y_test)
print(f"Accuracy: {score*100:.1f}%")
```

**Learn:**
- Why split data?
- K-Fold Cross-Validation
- Stratified splitting

**Practice:**
- Split and train on any Kaggle dataset
- Compare 70-30 vs 80-20 split

---

### Day 31-32: Accuracy, Precision, Recall
**Real-world example:** Medical cancer detection

```
Imagine testing 100 people:
- 90 don't have cancer
- 10 have cancer

Model predicts:
- 85 correctly identified as healthy ✅
- 5 false alarms (healthy but predicted cancer) ⚠️
- 8 correctly identified as having cancer ✅
- 2 missed cases (have cancer but predicted healthy) ❌

Accuracy = 93% (85+8)/100
Precision = 62% (8)/(8+5) → Of positive predictions, how many correct?
Recall = 80% (8)/(8+2) → Of actual positives, how many caught?
```

```python
from sklearn.metrics import classification_report, confusion_matrix

predictions = model.predict(X_test)
print(classification_report(y_test, predictions))
print(confusion_matrix(y_test, predictions))
```

**Learn:**
- Confusion matrix
- When precision matters (spam detection)
- When recall matters (cancer detection)

**Practice:**
- Build fraud detection model
- Optimize for recall

---

### Day 33-34: Hyperparameter Tuning
**Real-world example:** Finding the perfect cookie recipe

```
🍪 Making cookies:
- Too much sugar → Too sweet
- Too little sugar → Bland
- Finding the RIGHT amount → Perfect! ✨

ML Models have "settings" (hyperparameters):
- Learning rate
- Number of trees
- Depth of tree
```

```python
from sklearn.model_selection import GridSearchCV

# Testing different "settings"
param_grid = {
    'n_estimators': [50, 100, 200],
    'max_depth': [5, 10, 15]
}

grid_search = GridSearchCV(
    RandomForestClassifier(),
    param_grid,
    cv=5
)

grid_search.fit(X_train, y_train)
print(f"Best settings: {grid_search.best_params_}")
```

**Learn:**
- Grid Search
- Random Search
- Common hyperparameters

**Practice:**
- Tune a Decision Tree
- Improve Month 1 project

---

### Day 35: Week 5 Revision
**Quiz yourself:**
- What's the difference between precision and recall?
- When should you use cross-validation?
- Draw a confusion matrix and explain it

---

## 📖 Week 6: Feature Engineering

### Day 36-37: Feature Selection
**Real-world example:** Choosing what to wear

```
Going to beach → Choose based on:
✅ Weather (important)
✅ Temperature (important)
❌ Stock market prices (not relevant!)
❌ Your neighbor's name (not relevant!)

Feature Selection = Picking IMPORTANT variables
```

```python
from sklearn.feature_selection import SelectKBest, f_classif

# Select top 5 important features
selector = SelectKBest(f_classif, k=5)
X_new = selector.fit_transform(X, y)

# See which features were selected
selected_features = X.columns[selector.get_support()]
print(f"Important features: {list(selected_features)}")
```

**Learn:**
- Correlation analysis
- Feature importance
- Removing redundant features

**Practice:**
- Analyze Titanic dataset
- Find top 5 survival predictors

---

### Day 38-39: Feature Creation
**Real-world example:** Creating new information from existing data

```
You have:
- Birth Year: 1995
- Current Year: 2025

You create:
- Age: 2025 - 1995 = 30 (NEW feature!)

You have:
- Monthly Income: $3000
- Monthly Rent: $1000

You create:
- Savings: $2000 (NEW feature!)
```

```python
# Example: E-commerce dataset
df['total_spent'] = df['price'] * df['quantity']
df['is_weekend'] = df['day_of_week'].isin([6, 7])
df['price_per_item'] = df['total_price'] / df['num_items']

# Date features
df['month'] = df['date'].dt.month
df['is_holiday_season'] = df['month'].isin([11, 12])
```

**Learn:**
- Mathematical combinations
- Binning/Grouping
- Date-time features
- Text features (word count, etc.)

**Practice:**
- Create 5 new features for any dataset
- Improve model accuracy

---

### Day 40-41: Handling Missing Data
**Real-world example:** Survey with unanswered questions

```
Survey responses:
Name    | Age | Income | City
--------|-----|--------|--------
Alice   | 25  | 50000  | NYC
Bob     | ??  | 60000  | LA
Charlie | 30  | ?????? | Chicago

Options:
1. Delete rows (lose data) ❌
2. Fill with average (Age = 27.5) ✅
3. Fill with most common value ✅
4. Predict using other columns ✅✅
```

```python
# Strategy 1: Fill with mean
df['age'].fillna(df['age'].mean(), inplace=True)

# Strategy 2: Fill with median
df['income'].fillna(df['income'].median(), inplace=True)

# Strategy 3: Fill with mode (most common)
df['city'].fillna(df['city'].mode()[0], inplace=True)

# Strategy 4: Forward fill (use previous value)
df['temperature'].fillna(method='ffill', inplace=True)

# Check missing data
print(df.isnull().sum())
```

**Learn:**
- Detecting missing values
- Imputation strategies
- When to delete vs fill

**Practice:**
- Clean a messy dataset from Kaggle
- Try all imputation methods

---

### Day 42: Week 6 Revision
**Practical exercise:**
- Take raw dataset
- Handle missing values
- Create new features
- Select best features
- Train model and compare before/after

---

## 📖 Week 7: Unsupervised Learning

### Day 43-44: K-Means Clustering
**Real-world example:** Grouping your Spotify songs

```
You have 1000 songs. Group them into 5 playlists:
🎵 Playlist 1: High energy, dance music
🎵 Playlist 2: Calm, study music
🎵 Playlist 3: Sad, emotional songs
🎵 Playlist 4: Rock, intense music
🎵 Playlist 5: Pop, mainstream hits

K-Means does this automatically!
```

```python
from sklearn.cluster import KMeans
import matplotlib.pyplot as plt

# Customer data: [age, annual_spending]
customers = [[25, 30000], [30, 50000], [22, 25000], 
             [45, 80000], [50, 90000], [28, 35000]]

# Group into 2 clusters
kmeans = KMeans(n_clusters=2, random_state=42)
clusters = kmeans.fit_predict(customers)

# Visualize
plt.scatter([c[0] for c in customers], 
            [c[1] for c in customers], 
            c=clusters, cmap='viridis')
plt.xlabel('Age')
plt.ylabel('Spending')
plt.title('Customer Segments')
plt.show()
```

**Real applications:**
- Customer segmentation (marketing)
- Image compression
- Anomaly detection

**Learn:**
- How K-Means works
- Choosing K (elbow method)
- Interpreting clusters

**Mini-Project:** Segment customers for targeted marketing

---

### Day 45-46: Principal Component Analysis (PCA)
**Real-world example:** Describing a person

```
You can describe someone with 100 features:
- Height, weight, age, hair color, eye color...
- Style, personality, interests, hobbies...

OR summarize in 3 key features:
1. "Tall athletic person"
2. "Young and energetic"
3. "Creative and artistic"

PCA does this with data! (Dimension reduction)
```

```python
from sklearn.decomposition import PCA

# Dataset with 20 features
X = df.drop('target', axis=1)  # 20 columns

# Reduce to 2 most important features
pca = PCA(n_components=2)
X_reduced = pca.fit_transform(X)

# Visualize
plt.scatter(X_reduced[:, 0], X_reduced[:, 1], c=y)
plt.title('Data in 2D')
plt.show()

# See how much info retained
print(f"Info retained: {sum(pca.explained_variance_ratio_)*100:.1f}%")
```

**Learn:**
- Dimensionality reduction
- Variance explained
- When to use PCA

**Practice:**
- Reduce MNIST digits to 2D
- Visualize clusters

---

### Day 47-48: Anomaly Detection
**Real-world example:** Credit card fraud

```
Normal transactions:
💳 Coffee: $5
💳 Groceries: $80
💳 Gas: $50

Suspicious transaction:
🚨 Luxury watch: $5000 (ANOMALY!)
```

```python
from sklearn.ensemble import IsolationForest

# Transaction amounts
transactions = [[5], [80], [50], [45], [70], [5000], [55]]

model = IsolationForest(contamination=0.1)
predictions = model.fit_predict(transactions)

# -1 = anomaly, 1 = normal
for i, pred in enumerate(predictions):
    status = "🚨 FRAUD" if pred == -1 else "✅ Normal"
    print(f"${transactions[i][0]}: {status}")
```

**Learn:**
- Isolation Forest
- One-class SVM
- Setting thresholds

**Mini-Project:** Network intrusion detection

---

### Day 49: Week 7 Revision
**Compare:**
- Supervised vs Unsupervised learning
- When to use clustering?
- When to use PCA?

---

## 📖 Week 8: Portfolio Project #2

### Day 50-55: Build Image Classifier (Transfer Learning)
**Project: Dog vs Cat Classifier Web App**

**Real-world application:** Content moderation, image search

**What you'll build:**
```
📁 dog-cat-classifier/
├── 📄 train_model.py (Train CNN)
├── 📄 app.py (Flask web app)
├── 📄 model.h5 (Saved model)
├── 📁 templates/
│   └── 📄 index.html
├── 📁 static/
│   └── 📄 style.css
└── 📄 README.md
```

**Skills demonstrated:**
- Deep Learning basics
- Transfer Learning (VGG16/ResNet)
- Building web apps
- Model deployment

**Steps:**
1. Load pre-trained model
2. Fine-tune on dog/cat images
3. Build Flask interface
4. Deploy to Hugging Face Spaces (free!)

---

### Day 56: Month 2 Complete Revision

**Master checklist:**
- [ ] Understand all evaluation metrics
- [ ] Can perform feature engineering
- [ ] Built clustering project
- [ ] Deployed image classifier
- [ ] GitHub has 2 complete projects

**Month 2 Achievement:** You're now an ML practitioner! 🎉

---

## 🎯 Portfolio Status After Month 2

Your GitHub should have:
1. ✅ Customer Churn Predictor (ML)
2. ✅ Image Classifier Web App (DL)
3. ✅ Clean, documented code
4. ✅ README files with results

---

**Next:** [Month 3 - Deep Learning & Neural Networks →](month-3.md)
