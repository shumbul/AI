# 🎯 Month 1: Python + AI Foundations

> **Goal:** Master Python for AI and understand core ML concepts  
> **Time:** 4 weeks | ~3-4 hours/day  
> **Outcome:** Build your first ML model

---

## 📖 Week 1: Python Essentials for AI

### Day 1-2: Python Basics Refresher
**Real-world example:** Automating your daily task list

```python
# Example: Simple task manager
tasks = ["Learn Python", "Build AI model", "Apply for jobs"]

for task in tasks:
    print(f"✅ {task}")
```

**Learn:**
- Variables, data types, lists, dictionaries
- Loops and conditionals
- Functions

**Practice:**
- Create a personal expense tracker
- Build a simple calculator

---

### Day 3-4: NumPy (Arrays & Math)
**Real-world example:** Analyzing your monthly expenses

```python
import numpy as np

# Your monthly expenses
expenses = np.array([500, 300, 200, 150])
print(f"Total spent: ${expenses.sum()}")
print(f"Average: ${expenses.mean()}")
print(f"Highest: ${expenses.max()}")
```

**Learn:**
- Arrays and matrices
- Mathematical operations
- Indexing and slicing

**Practice:**
- Calculate statistics on your daily screen time
- Analyze temperature data

---

### Day 5-6: Pandas (Data Analysis)
**Real-world example:** Analyzing Netflix viewing history

```python
import pandas as pd

# Sample viewing data
df = pd.DataFrame({
    'show': ['Stranger Things', 'The Crown', 'Squid Game'],
    'hours_watched': [15, 8, 10],
    'rating': [5, 4, 5]
})

print(df.describe())
print(f"Most watched: {df.loc[df['hours_watched'].idxmax(), 'show']}")
```

**Learn:**
- DataFrames and Series
- Reading CSV files
- Filtering and grouping data

**Practice:**
- Analyze a dataset of your choice from Kaggle
- Create visualizations of your findings

---

### Day 7: Matplotlib & Seaborn (Visualization)
**Real-world example:** Visualizing smartphone usage patterns

```python
import matplotlib.pyplot as plt

apps = ['Instagram', 'WhatsApp', 'YouTube', 'TikTok']
hours = [2, 3, 4, 1]

plt.bar(apps, hours, color='skyblue')
plt.title('📱 Daily App Usage')
plt.ylabel('Hours')
plt.show()
```

**Learn:**
- Creating charts (bar, line, scatter)
- Customizing plots
- Subplots

**Practice:**
- Visualize your daily routine
- Create a mini-dashboard

---

## 📖 Week 2: Machine Learning Concepts

### Day 8-9: What is Machine Learning?
**Real-world example:** Netflix recommendations, Spotify playlists, Instagram filters

**Understand:**
- Supervised vs Unsupervised Learning
- Training vs Testing
- Features and Labels

**Visual Analogy:**
```
🎓 Teaching a kid to identify fruits:
- Show 100 apples (training data)
- Kid learns: "Red, round, has stem = Apple"
- Test with new apple → Kid recognizes it ✅
```

**Practice:**
- Watch: 3Blue1Brown "But what is a Neural Network?"
- Read: 10 real-world AI applications

---

### Day 10-11: Linear Regression
**Real-world example:** Predicting house prices based on size

```python
from sklearn.linear_model import LinearRegression

# House sizes (sq ft) and prices ($1000s)
sizes = [[600], [800], [1000], [1200]]
prices = [150, 200, 250, 300]

model = LinearRegression()
model.fit(sizes, prices)

# Predict price for 900 sq ft house
prediction = model.predict([[900]])
print(f"Predicted price: ${prediction[0]:.0f}k")
```

**Learn:**
- Line of best fit
- Model training
- Making predictions

**Mini-Project:** Predict your exam scores based on study hours

---

### Day 12-13: Classification Basics
**Real-world example:** Email spam detection

```python
from sklearn.naive_bayes import MultinomialNB
from sklearn.feature_extraction.text import CountVectorizer

# Sample emails
emails = ["Win free money now!", "Meeting at 3pm", "Claim your prize"]
labels = [1, 0, 1]  # 1=spam, 0=not spam

vectorizer = CountVectorizer()
X = vectorizer.fit_transform(emails)

model = MultinomialNB()
model.fit(X, labels)

# Test
test_email = ["Schedule meeting tomorrow"]
test_X = vectorizer.transform(test_email)
print("Spam" if model.predict(test_X)[0] == 1 else "Not Spam")
```

**Learn:**
- Classification vs Regression
- Training classifiers
- Accuracy metrics

**Mini-Project:** Build a fake news detector (simple version)

---

### Day 14: Week 1-2 Revision + Quiz
**Activities:**
- Review all code examples
- Take online quiz
- Explain concepts to a friend (best way to learn!)

---

## 📖 Week 3: Core ML Algorithms

### Day 15-16: Decision Trees
**Real-world example:** Deciding if you should go outside

```
Is it raining?
├─ YES → Stay home 🏠
└─ NO → Is it hot?
    ├─ YES → Go to beach 🏖️
    └─ NO → Go for walk 🚶
```

```python
from sklearn.tree import DecisionTreeClassifier

# Weather conditions: [temperature, humidity, wind]
X = [[25, 70, 10], [30, 85, 5], [20, 60, 15], [35, 90, 5]]
y = ['beach', 'beach', 'walk', 'beach']

model = DecisionTreeClassifier()
model.fit(X, y)

# Today's weather: 28°C, 75% humidity, 8 wind
prediction = model.predict([[28, 75, 8]])
print(f"You should go to: {prediction[0]}")
```

**Learn:**
- How decisions are made
- Tree splitting
- Overfitting

**Mini-Project:** Build a movie recommender

---

### Day 17-18: K-Nearest Neighbors (KNN)
**Real-world example:** Recommending movies like your favorites

**Concept:**
```
You like "Inception" → Find 5 similar movies
Similar = Same genre, director, actors, ratings
```

```python
from sklearn.neighbors import KNeighborsClassifier

# Movie features: [action_level, romance_level]
X = [[9, 1], [8, 2], [1, 9], [2, 8], [7, 3]]
y = ['Action', 'Action', 'Romance', 'Romance', 'Action']

model = KNeighborsClassifier(n_neighbors=3)
model.fit(X, y)

# New movie: action=6, romance=4
prediction = model.predict([[6, 4]])
print(f"Genre: {prediction[0]}")
```

**Learn:**
- Distance metrics
- Choosing K value
- When to use KNN

**Mini-Project:** Song genre classifier

---

### Day 19-20: Random Forests
**Real-world example:** Medical diagnosis (asking multiple doctors)

```
🌲 Tree 1: "It's a cold" (based on symptoms)
🌲 Tree 2: "It's allergies" (based on season)
🌲 Tree 3: "It's a cold" (based on temperature)
🌲 Tree 4: "It's a cold" (based on duration)

🏆 Majority vote: "It's a cold"
```

**Learn:**
- Ensemble learning
- Bagging
- Feature importance

**Mini-Project:** Predict customer satisfaction

---

### Day 21: Week 3 Revision
**Activities:**
- Compare all algorithms learned
- When to use which algorithm?
- Code all examples from memory

---

## 📖 Week 4: First Real Project

### Day 22-26: Portfolio Project #1
**Project: Customer Churn Prediction**

**Real-world scenario:** Telecom company wants to predict which customers will leave

**Steps:**
1. Load customer data (provided dataset)
2. Clean and explore data
3. Train multiple models
4. Compare accuracy
5. Make predictions

**Your GitHub portfolio will have:**
```
📁 customer-churn-predictor/
├── 📄 data.csv
├── 📄 analysis.ipynb
├── 📄 model.py
├── 📄 README.md (with results)
└── 📄 requirements.txt
```

**Skills demonstrated:**
- Data cleaning
- Model training
- Model comparison
- Documentation

---

### Day 27-28: Week 4 Revision + Month Summary

**Revision checklist:**
- ✅ Python libraries (NumPy, Pandas)
- ✅ ML concepts (supervised, unsupervised)
- ✅ Algorithms (Linear Regression, Decision Trees, KNN, Random Forest)
- ✅ First portfolio project

**Month 1 Achievement:** You can now build basic ML models! 🎉

---

## 📝 Study Tips for Slow Learners

1. **Spaced Repetition Schedule:**
   - Review Day 1 content on Day 4, Day 7, Day 14
   - Review Day 2 content on Day 5, Day 8, Day 15
   - (Pattern: +3 days, +6 days, +12 days)

2. **Active Learning:**
   - Don't just read code - TYPE it
   - Modify examples to use YOUR data
   - Explain concepts out loud

3. **Visual Learning:**
   - Draw diagrams for each algorithm
   - Use colored pens for notes
   - Watch videos before reading text

4. **Real-world Connection:**
   - For every concept, find 3 real uses
   - Think: "How does Instagram use this?"
   - Create examples from your daily life

---

## 🎯 End of Month 1 Checklist

- [ ] Completed all daily exercises
- [ ] Built Customer Churn Predictor
- [ ] GitHub repository created
- [ ] Can explain each algorithm to a non-technical person
- [ ] Ready for Month 2: Advanced ML

---

**Next:** [Month 2 - Machine Learning Essentials →](month-2.md)
