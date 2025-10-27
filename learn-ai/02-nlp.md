# 💬 Natural Language Processing (NLP) - Complete Guide

> How machines understand and generate human language

---

## 📖 Table of Contents

1. [Introduction to NLP](#introduction)
2. [Text Preprocessing](#text-preprocessing)
3. [Text Representation](#text-representation)
4. [Traditional NLP Techniques](#traditional-nlp)
5. [Recurrent Neural Networks](#rnns)
6. [Transformers & Attention](#transformers)
7. [Large Language Models](#llms)
8. [Common NLP Tasks](#nlp-tasks)
9. [Practical Projects](#practical-projects)
10. [Advanced Topics](#advanced-topics)

---

## 🌟 Introduction to NLP

### What is Natural Language Processing?

**NLP** = Teaching computers to understand, interpret, and generate human language.

```
Humans communicate with language:
"The movie was amazing!" → Positive sentiment
"Book a flight to NYC" → Intent: Travel booking

Computers see text as:
[84, 104, 101, 32, 109, 111...] → ASCII codes

NLP bridges this gap!
```

### Real-World Applications

**AI You Use Daily:**
```
💬 ChatGPT: Conversational AI
🔍 Google Search: Understanding queries
📧 Gmail Smart Compose: Text completion
🗣️ Siri/Alexa: Voice assistants
📱 Autocorrect: Spelling correction
🌐 Google Translate: Language translation
📊 Sentiment Analysis: Customer reviews
📰 News Summarization: Article summaries
```

### NLP vs Computer Vision

```
Computer Vision:        NLP:
Input: Images          Input: Text
Spatial structure      Sequential structure
Fixed dimensions       Variable length
Pixels → Objects       Words → Meaning

Common ground: Both use deep learning!
```

---

## 🔧 Text Preprocessing

### Why Preprocessing Matters

```
Raw text:
"I LOVED the movie!!! It's THE best movie ever! 🎬"

Challenges:
- Case sensitivity (LOVED vs loved)
- Punctuation (!!!)
- Stop words (the, is, it)
- Emojis (🎬)
- Spelling errors

Preprocessing makes text clean and consistent
```

### Step-by-Step Preprocessing

#### 1. **Lowercasing**

```python
text = "I LOVE Python Programming!"
text = text.lower()
print(text)  # "i love python programming!"

# Why: "Python" and "python" are same word
# When not to: Named entities (Google vs google)
```

#### 2. **Removing Punctuation**

```python
import string

text = "Hello, world! How are you?"
text = text.translate(str.maketrans('', '', string.punctuation))
print(text)  # "Hello world How are you"

# Why: Punctuation usually doesn't add meaning
# Exception: Emoticons :) or special punctuation (!?)
```

#### 3. **Tokenization** (Split into words)

```python
# Word tokenization
from nltk.tokenize import word_tokenize

text = "Natural Language Processing is amazing!"
tokens = word_tokenize(text)
print(tokens)
# ['Natural', 'Language', 'Processing', 'is', 'amazing', '!']

# Sentence tokenization
from nltk.tokenize import sent_tokenize

text = "Hello world. How are you? I'm fine."
sentences = sent_tokenize(text)
print(sentences)
# ['Hello world.', 'How are you?', "I'm fine."]

# Advanced: Handle contractions
text = "I'm learning. It's great!"
tokens = word_tokenize(text)
# ['I', "'m", 'learning', '.', 'It', "'s", 'great', '!']
```

#### 4. **Removing Stop Words**

```python
from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize

stop_words = set(stopwords.words('english'))

text = "This is a sample sentence showing off stop word filtration"
tokens = word_tokenize(text.lower())

filtered_tokens = [w for w in tokens if w not in stop_words]
print(filtered_tokens)
# ['sample', 'sentence', 'showing', 'stop', 'word', 'filtration']

# Common stop words: a, an, the, is, are, was, were, this, that...

# Why: Focus on meaningful words
# When not to: Sentiment analysis ("not good" → "good" ❌)
```

#### 5. **Stemming** (Reduce to root form)

```python
from nltk.stem import PorterStemmer

stemmer = PorterStemmer()

words = ["running", "runs", "ran", "runner", "easily", "fairly"]
stems = [stemmer.stem(w) for w in words]
print(stems)
# ['run', 'run', 'ran', 'runner', 'easili', 'fairli']

# Aggressive: Cuts off suffixes
# Fast but sometimes incorrect (easili?)
```

#### 6. **Lemmatization** (Reduce to dictionary form)

```python
from nltk.stem import WordNetLemmatizer

lemmatizer = WordNetLemmatizer()

words = ["running", "runs", "ran", "better", "geese"]
lemmas = [lemmatizer.lemmatize(w, pos='v') for w in words]
print(lemmas)
# ['run', 'run', 'run', 'better', 'geese']

# Better than stemming: Uses dictionary
# Slower but more accurate
# Needs POS (Part of Speech) tags
```

#### 7. **Removing Special Characters & Numbers**

```python
import re

text = "Contact me at john123@email.com or call 555-1234"
text = re.sub(r'[^a-zA-Z\s]', '', text)
print(text)
# "Contact me at johnemail or call "

# Customize based on task:
# - Keep numbers for financial text
# - Keep URLs for web scraping
# - Keep emails for contact extraction
```

### Complete Preprocessing Pipeline

```python
import nltk
from nltk.tokenize import word_tokenize
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer
import string
import re

def preprocess_text(text, 
                    lowercase=True,
                    remove_punctuation=True,
                    remove_stopwords=True,
                    lemmatize=True):
    """Complete preprocessing pipeline"""
    
    # Lowercase
    if lowercase:
        text = text.lower()
    
    # Remove URLs
    text = re.sub(r'http\S+|www\S+', '', text)
    
    # Remove mentions and hashtags
    text = re.sub(r'@\w+|#\w+', '', text)
    
    # Remove special characters and numbers
    text = re.sub(r'[^a-zA-Z\s]', '', text)
    
    # Tokenize
    tokens = word_tokenize(text)
    
    # Remove punctuation
    if remove_punctuation:
        tokens = [t for t in tokens if t not in string.punctuation]
    
    # Remove stop words
    if remove_stopwords:
        stop_words = set(stopwords.words('english'))
        tokens = [t for t in tokens if t not in stop_words]
    
    # Lemmatize
    if lemmatize:
        lemmatizer = WordNetLemmatizer()
        tokens = [lemmatizer.lemmatize(t) for t in tokens]
    
    return tokens

# Example
text = "I'm LOVING this NLP tutorial!!! Check it out at http://example.com #NLP"
processed = preprocess_text(text)
print(processed)
# ['loving', 'nlp', 'tutorial', 'check']
```

---

## 📊 Text Representation

### The Challenge: Text → Numbers

```
Machine Learning needs numbers, not words!

Text: "I love programming"
Need: [0.5, 0.2, -0.1, 0.8, ...]

How to convert?
```

### 1. **Bag of Words (BoW)**

```python
from sklearn.feature_extraction.text import CountVectorizer

corpus = [
    "I love programming",
    "I love Python",
    "Programming is fun"
]

# Create BoW
vectorizer = CountVectorizer()
X = vectorizer.fit_transform(corpus)

# Vocabulary
print(vectorizer.get_feature_names_out())
# ['fun', 'is', 'love', 'programming', 'python']

# Vectors
print(X.toarray())
# [[0 0 1 1 0]  → "I love programming"
#  [0 0 1 0 1]  → "I love Python"
#  [1 1 0 1 0]] → "Programming is fun"

# Pros: Simple, interpretable
# Cons: 
# - Ignores word order
# - Large vocabulary → huge vectors
# - No semantic meaning
```

### 2. **TF-IDF** (Term Frequency-Inverse Document Frequency)

```python
from sklearn.feature_extraction.text import TfidfVectorizer

corpus = [
    "The cat sat on the mat",
    "The dog sat on the log",
    "Cats and dogs are great pets"
]

# Create TF-IDF
vectorizer = TfidfVectorizer()
X = vectorizer.fit_transform(corpus)

print(X.toarray())

# How it works:
# TF-IDF = (Word frequency in document) × (Rareness across documents)

# Common words (the, on) → Low score
# Rare words (cat, dog) → High score

# Example:
# "the" appears in all docs → Low TF-IDF
# "cat" appears in 1 doc → High TF-IDF

# Pros: Better than BoW, weights important words
# Cons: Still ignores word order, no semantic meaning
```

### 3. **Word Embeddings** (Word2Vec, GloVe)

```python
# Words → Dense vectors that capture meaning!
# Similar words → Similar vectors

import gensim.downloader as api

# Load pre-trained Word2Vec
model = api.load('word2vec-google-news-300')

# Get vector for word
vector = model['python']
print(vector.shape)  # (300,) - 300 dimensions!

# Find similar words
similar = model.most_similar('python', topn=5)
print(similar)
# [('java', 0.72), ('programming', 0.69), ('ruby', 0.68), ...]

# Word arithmetic!
result = model.most_similar(positive=['king', 'woman'], 
                            negative=['man'], topn=1)
print(result)  # [('queen', 0.71)]

# king - man + woman ≈ queen! 🤯

# Pros: 
# - Captures semantic meaning
# - Similar words have similar vectors
# - Can do word arithmetic

# Cons:
# - Fixed vocabulary
# - One vector per word (bank = financial institution or river bank?)
```

### 4. **Sentence Embeddings**

```python
from sentence_transformers import SentenceTransformer

# Load model
model = SentenceTransformer('all-MiniLM-L6-v2')

sentences = [
    "I love programming",
    "Programming is my passion",
    "I enjoy eating pizza"
]

# Get embeddings
embeddings = model.encode(sentences)
print(embeddings.shape)  # (3, 384)

# Compare similarity
from scipy.spatial.distance import cosine

sim_1_2 = 1 - cosine(embeddings[0], embeddings[1])
sim_1_3 = 1 - cosine(embeddings[0], embeddings[2])

print(f"Similarity 1-2: {sim_1_2:.3f}")  # High (similar meaning)
print(f"Similarity 1-3: {sim_1_3:.3f}")  # Low (different topics)

# Use for:
# - Semantic search
# - Text classification
# - Clustering documents
```

### 5. **Contextual Embeddings** (BERT, GPT)

```python
from transformers import BertTokenizer, BertModel
import torch

# Load BERT
tokenizer = BertTokenizer.from_pretrained('bert-base-uncased')
model = BertModel.from_pretrained('bert-base-uncased')

# Two meanings of "bank"
sentences = [
    "I went to the bank to deposit money",
    "I sat by the river bank"
]

for sentence in sentences:
    # Tokenize
    inputs = tokenizer(sentence, return_tensors='pt')
    
    # Get embeddings
    with torch.no_grad():
        outputs = model(**inputs)
    
    # Get embedding for "bank"
    tokens = tokenizer.tokenize(sentence)
    bank_idx = tokens.index('bank')
    bank_embedding = outputs.last_hidden_state[0][bank_idx]
    
    print(f"Sentence: {sentence}")
    print(f"Bank embedding shape: {bank_embedding.shape}")
    # Different embeddings for each context!

# Pros:
# - Context-aware (same word, different contexts = different vectors)
# - State-of-the-art performance
# - Transfer learning friendly

# Cons:
# - Computationally expensive
# - Requires more memory
```

---

## 📚 Traditional NLP Techniques

### Sentiment Analysis (Classical Approach)

```python
from textblob import TextBlob

# Simple sentiment analysis
text = "I absolutely love this product! It's amazing!"
blob = TextBlob(text)

print(f"Polarity: {blob.sentiment.polarity}")  # -1 to 1
print(f"Subjectivity: {blob.sentiment.subjectivity}")  # 0 to 1

# Polarity: 1.0 (very positive!)
# Subjectivity: 0.9 (very subjective)

# Rule-based: Uses dictionary of positive/negative words
# Fast but limited
```

### Naive Bayes Classification

```python
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.model_selection import train_test_split

# Sample data
texts = [
    "Free money now!", "Win a lottery!", "Hello friend",
    "Meeting at 3pm", "Claim your prize!", "Project update"
]
labels = [1, 1, 0, 0, 1, 0]  # 1=spam, 0=ham

# Vectorize
vectorizer = CountVectorizer()
X = vectorizer.fit_transform(texts)

# Split
X_train, X_test, y_train, y_test = train_test_split(X, labels, test_size=0.2)

# Train
model = MultinomialNB()
model.fit(X_train, y_train)

# Predict
new_text = ["Win free money now!"]
new_X = vectorizer.transform(new_text)
prediction = model.predict(new_X)
print(f"Prediction: {'Spam' if prediction[0] == 1 else 'Ham'}")

# Works well for:
# - Text classification
# - Spam detection
# - Fast baseline
```

### Named Entity Recognition (NER)

```python
import spacy

# Load model
nlp = spacy.load("en_core_web_sm")

text = "Apple Inc. was founded by Steve Jobs in Cupertino, California"
doc = nlp(text)

# Extract entities
for ent in doc.ents:
    print(f"{ent.text} → {ent.label_}")

# Output:
# Apple Inc. → ORG (Organization)
# Steve Jobs → PERSON
# Cupertino → GPE (Geopolitical Entity)
# California → GPE

# Applications:
# - Information extraction
# - Question answering
# - Knowledge graphs
```

### Part-of-Speech (POS) Tagging

```python
import nltk
from nltk import pos_tag, word_tokenize

text = "The quick brown fox jumps over the lazy dog"
tokens = word_tokenize(text)
pos_tags = pos_tag(tokens)

print(pos_tags)
# [('The', 'DT'), ('quick', 'JJ'), ('brown', 'JJ'), 
#  ('fox', 'NN'), ('jumps', 'VBZ'), ...]

# DT = Determiner
# JJ = Adjective
# NN = Noun
# VBZ = Verb

# Use for:
# - Lemmatization
# - Grammar checking
# - Information extraction
```

---

## 🔄 Recurrent Neural Networks (RNNs)

### Why RNNs for Text?

```
Regular NN: Treats each word independently
RNN: Remembers previous words!

Example: "The cat sat on the ___"
Regular NN: Only sees "the" → Can't predict
RNN: Sees "The cat sat on the" → Predicts "mat"

RNNs have MEMORY!
```

### Basic RNN

```python
from keras.models import Sequential
from keras.layers import SimpleRNN, Dense, Embedding

vocab_size = 10000
embedding_dim = 128
max_length = 100

model = Sequential([
    Embedding(vocab_size, embedding_dim, input_length=max_length),
    SimpleRNN(64),  # 64 hidden units
    Dense(1, activation='sigmoid')  # Binary classification
])

model.compile(optimizer='adam', loss='binary_crossentropy', metrics=['accuracy'])

# How RNN works:
# h_t = tanh(W_hh * h_(t-1) + W_xh * x_t)
#       ↑                     ↑
#   Previous state      Current input
```

### LSTM (Long Short-Term Memory)

```python
from keras.layers import LSTM

# Solves RNN's vanishing gradient problem
# Can remember long-term dependencies!

model = Sequential([
    Embedding(vocab_size, embedding_dim, input_length=max_length),
    LSTM(64, return_sequences=True),  # Stack LSTMs
    LSTM(32),
    Dense(1, activation='sigmoid')
])

# LSTM has gates:
# - Forget gate: What to forget from memory
# - Input gate: What new info to store
# - Output gate: What to output

# Example: 
# "The cat, which was very old and had gray fur, sat on the mat"
# LSTM remembers "cat" even after long description!
```

### GRU (Gated Recurrent Unit)

```python
from keras.layers import GRU

# Simplified LSTM
# Fewer parameters, trains faster
# Often similar performance

model = Sequential([
    Embedding(vocab_size, embedding_dim, input_length=max_length),
    GRU(64),
    Dense(1, activation='sigmoid')
])

# When to use:
# - Limited data → GRU (simpler)
# - Large data → LSTM (more capacity)
```

### Bidirectional RNN

```python
from keras.layers import Bidirectional

# Process sequence in both directions!
# Forward: "The cat sat on the mat"
# Backward: "tam eht no tas tac ehT"

model = Sequential([
    Embedding(vocab_size, embedding_dim, input_length=max_length),
    Bidirectional(LSTM(64)),
    Dense(1, activation='sigmoid')
])

# Better for:
# - Classification (see whole sentence)
# - Named Entity Recognition
# - Sentiment Analysis

# Not for:
# - Text generation (can't see future!)
```

### Sequence-to-Sequence (Seq2Seq)

```python
from keras.layers import Input, LSTM, Dense
from keras.models import Model

# Encoder-Decoder architecture
# Translation: English → French

# Encoder
encoder_inputs = Input(shape=(None,))
encoder_embedding = Embedding(vocab_size, 256)(encoder_inputs)
encoder_lstm = LSTM(256, return_state=True)
encoder_outputs, state_h, state_c = encoder_lstm(encoder_embedding)
encoder_states = [state_h, state_c]

# Decoder
decoder_inputs = Input(shape=(None,))
decoder_embedding = Embedding(vocab_size, 256)(decoder_inputs)
decoder_lstm = LSTM(256, return_sequences=True, return_state=True)
decoder_outputs, _, _ = decoder_lstm(decoder_embedding, 
                                      initial_state=encoder_states)
decoder_dense = Dense(vocab_size, activation='softmax')
decoder_outputs = decoder_dense(decoder_outputs)

# Model
model = Model([encoder_inputs, decoder_inputs], decoder_outputs)

# Applications:
# - Machine translation
# - Text summarization
# - Chatbots
```

---

## 🚀 Transformers & Attention

### The Attention Mechanism

**Problem with RNNs:**
```
Long sentence → Information gets compressed → Loses details

"The cat, which was very fluffy and loved to play with toys, sat on the mat"
RNN: [compressed vector] → Hard to remember "cat" by the end
```

**Solution: Attention!**
```
"Which words should I focus on?"

Query: "What sat?"
Attends to: "cat" (high), "sat" (high), "mat" (medium)
Ignores: "which", "was", "very", "fluffy"...

Attention = Dynamic focus on relevant parts
```

### Self-Attention (Core of Transformers)

```python
import torch
import torch.nn as nn

class SelfAttention(nn.Module):
    def __init__(self, embed_size, heads):
        super(SelfAttention, self).__init__()
        self.embed_size = embed_size
        self.heads = heads
        self.head_dim = embed_size // heads
        
        self.values = nn.Linear(embed_size, embed_size)
        self.keys = nn.Linear(embed_size, embed_size)
        self.queries = nn.Linear(embed_size, embed_size)
        self.fc_out = nn.Linear(embed_size, embed_size)
    
    def forward(self, values, keys, query, mask):
        N = query.shape[0]
        value_len, key_len, query_len = values.shape[1], keys.shape[1], query.shape[1]
        
        # Split embedding into self.heads pieces
        values = self.values(values)
        keys = self.keys(keys)
        queries = self.queries(query)
        
        # Calculate attention scores
        energy = torch.einsum("nqhd,nkhd->nhqk", [queries, keys])
        
        if mask is not None:
            energy = energy.masked_fill(mask == 0, float("-1e20"))
        
        attention = torch.softmax(energy / (self.embed_size ** (1/2)), dim=3)
        
        out = torch.einsum("nhql,nlhd->nqhd", [attention, values])
        out = self.fc_out(out)
        
        return out

# Self-attention allows each word to attend to every other word!
```

### Transformer Architecture

```
Input: "The cat sat on the mat"

1. Tokenize & Embed
   ↓
2. Add Position Encoding (where is each word?)
   ↓
3. Multi-Head Self-Attention (relate words to each other)
   ↓
4. Feed-Forward Network
   ↓
5. Repeat 3-4 multiple times (layers)
   ↓
6. Output

Key advantages:
✅ Parallel processing (not sequential like RNN)
✅ Captures long-range dependencies
✅ Attention shows what model focuses on
✅ Scalable (can be huge!)
```

### BERT (Bidirectional Encoder Representations from Transformers)

```python
from transformers import BertTokenizer, BertForSequenceClassification, Trainer, TrainingArguments

# Load pre-trained BERT
tokenizer = BertTokenizer.from_pretrained('bert-base-uncased')
model = BertForSequenceClassification.from_pretrained('bert-base-uncased', num_labels=2)

# Prepare data
texts = ["I love this movie!", "This movie is terrible"]
labels = [1, 0]  # 1=positive, 0=negative

# Tokenize
encodings = tokenizer(texts, truncation=True, padding=True, return_tensors='pt')

# Create dataset
class MovieDataset(torch.utils.data.Dataset):
    def __init__(self, encodings, labels):
        self.encodings = encodings
        self.labels = labels
    
    def __getitem__(self, idx):
        item = {key: val[idx] for key, val in self.encodings.items()}
        item['labels'] = torch.tensor(self.labels[idx])
        return item
    
    def __len__(self):
        return len(self.labels)

dataset = MovieDataset(encodings, labels)

# Train
training_args = TrainingArguments(
    output_dir='./results',
    num_train_epochs=3,
    per_device_train_batch_size=8,
    warmup_steps=500,
    weight_decay=0.01,
)

trainer = Trainer(
    model=model,
    args=training_args,
    train_dataset=dataset,
)

trainer.train()

# BERT is pre-trained on:
# 1. Masked Language Modeling: Predict [MASK] word
#    "The [MASK] sat on the mat" → "cat"
# 2. Next Sentence Prediction: Do sentences follow each other?
```

### GPT (Generative Pre-trained Transformer)

```python
from transformers import GPT2LMHeadModel, GPT2Tokenizer

# Load GPT-2
tokenizer = GPT2Tokenizer.from_pretrained('gpt2')
model = GPT2LMHeadModel.from_pretrained('gpt2')

# Generate text
prompt = "Once upon a time"
inputs = tokenizer.encode(prompt, return_tensors='pt')

# Generate
outputs = model.generate(
    inputs,
    max_length=100,
    num_return_sequences=1,
    temperature=0.7,  # Randomness (0=deterministic, 1=creative)
    top_k=50,         # Consider top 50 tokens
    top_p=0.95,       # Nucleus sampling
    do_sample=True
)

text = tokenizer.decode(outputs[0], skip_special_tokens=True)
print(text)

# GPT is pre-trained on:
# - Causal Language Modeling: Predict next word
#   "The cat sat" → "on"
# - Left-to-right (can't see future)
# - Great for generation!

# BERT vs GPT:
# BERT: Bidirectional, great for understanding
# GPT: Unidirectional, great for generation
```

---

## 🤖 Large Language Models (LLMs)

### What Makes LLMs Special?

```
Traditional NLP:
Task-specific models → Train for each task

LLMs (GPT-3, ChatGPT, Claude):
One model → Many tasks (Zero-shot, Few-shot)

Example:
Prompt: "Translate to French: Hello world"
Output: "Bonjour le monde"

No translation training needed! Emergent ability!
```

### Using GPT-3/GPT-4 (OpenAI API)

```python
import openai

openai.api_key = 'your-api-key'

# Simple completion
response = openai.ChatCompletion.create(
    model="gpt-3.5-turbo",
    messages=[
        {"role": "system", "content": "You are a helpful assistant."},
        {"role": "user", "content": "Explain quantum computing in simple terms"}
    ]
)

print(response.choices[0].message.content)

# Few-shot learning
response = openai.ChatCompletion.create(
    model="gpt-3.5-turbo",
    messages=[
        {"role": "system", "content": "You classify sentiment."},
        {"role": "user", "content": "I love this product!"},
        {"role": "assistant", "content": "Positive"},
        {"role": "user", "content": "This is terrible"},
        {"role": "assistant", "content": "Negative"},
        {"role": "user", "content": "It's okay I guess"}
    ]
)

print(response.choices[0].message.content)  # "Neutral"
```

### Fine-tuning LLMs

```python
# Fine-tune on your specific data

# Prepare data (JSONL format)
"""
{"prompt": "Customer: I hate this product! →", "completion": " Negative"}
{"prompt": "Customer: Amazing quality! →", "completion": " Positive"}
...
"""

# Upload and fine-tune
openai.File.create(file=open("training_data.jsonl"), purpose='fine-tune')
openai.FineTune.create(training_file="file-abc123", model="gpt-3.5-turbo")

# Use fine-tuned model
response = openai.ChatCompletion.create(
    model="ft:gpt-3.5-turbo:your-model",
    messages=[{"role": "user", "content": "Customer: This product rocks! →"}]
)
```

### Open-Source LLMs

```python
# Run LLMs locally!

# 1. Llama 2 (Meta)
from transformers import LlamaForCausalLM, LlamaTokenizer

model = LlamaForCausalLM.from_pretrained("meta-llama/Llama-2-7b-hf")
tokenizer = LlamaTokenizer.from_pretrained("meta-llama/Llama-2-7b-hf")

# 2. Mistral (Mistral AI)
from transformers import AutoModelForCausalLM, AutoTokenizer

model = AutoModelForCausalLM.from_pretrained("mistralai/Mistral-7B-v0.1")
tokenizer = AutoTokenizer.from_pretrained("mistralai/Mistral-7B-v0.1")

# 3. Falcon (TII)
model = AutoModelForCausalLM.from_pretrained("tiiuae/falcon-7b")

# Generate
inputs = tokenizer("Once upon a time", return_tensors="pt")
outputs = model.generate(**inputs, max_length=100)
text = tokenizer.decode(outputs[0])
```

### Prompt Engineering

```python
# Art of crafting effective prompts

# ❌ Bad prompt
"Write about AI"

# ✅ Good prompt
"""
Write a 200-word blog post about AI in healthcare.

Include:
- 2 specific examples
- Benefits and challenges
- Conclusion with future outlook

Tone: Professional but accessible
Audience: Healthcare professionals
"""

# Techniques:

# 1. Zero-shot
"Classify sentiment: I love this movie!"

# 2. Few-shot
"""
Positive: I love this!
Negative: This is terrible
Neutral: It's okay
Classify: Not bad I guess
"""

# 3. Chain-of-thought
"""
Question: If John has 5 apples and gives 2 to Mary, how many does he have?
Let's think step by step:
1. John starts with 5 apples
2. He gives away 2 apples
3. 5 - 2 = 3
Answer: John has 3 apples

Question: If Sarah has 10 oranges and eats 3, how many does she have?
Let's think step by step:
"""

# 4. Role-playing
"You are an expert Python programmer. Explain list comprehensions..."

# 5. Output formatting
"""
Generate a product review.
Format:
Rating: [1-5 stars]
Pros: [bullet points]
Cons: [bullet points]
Summary: [2 sentences]
"""
```

---

## 📋 Common NLP Tasks

### 1. Text Classification

```python
from transformers import pipeline

# Use pre-trained model
classifier = pipeline("text-classification", 
                      model="distilbert-base-uncased-finetuned-sst-2-english")

texts = [
    "I absolutely loved this movie!",
    "Worst experience ever",
    "It was okay"
]

results = classifier(texts)
for text, result in zip(texts, results):
    print(f"{text} → {result['label']} ({result['score']:.2f})")

# Applications:
# - Sentiment analysis
# - Spam detection
# - Topic classification
# - Intent detection
```

### 2. Named Entity Recognition

```python
from transformers import pipeline

ner = pipeline("ner", grouped_entities=True)

text = "Apple Inc. CEO Tim Cook announced new products in Cupertino"
entities = ner(text)

for entity in entities:
    print(f"{entity['word']} → {entity['entity_group']} ({entity['score']:.2f})")

# Apple Inc. → ORG (0.99)
# Tim Cook → PER (0.99)
# Cupertino → LOC (0.98)

# Applications:
# - Information extraction
# - Knowledge graphs
# - Question answering
```

### 3. Question Answering

```python
from transformers import pipeline

qa = pipeline("question-answering")

context = """
Machine learning is a subset of artificial intelligence. 
It focuses on training computers to learn from data.
Popular algorithms include neural networks and decision trees.
"""

question = "What is machine learning?"

result = qa(question=question, context=context)
print(f"Answer: {result['answer']}")
print(f"Confidence: {result['score']:.2f}")

# Applications:
# - Customer support bots
# - Search engines
# - Virtual assistants
```

### 4. Text Summarization

```python
from transformers import pipeline

summarizer = pipeline("summarization", model="facebook/bart-large-cnn")

article = """
Artificial intelligence has made remarkable progress in recent years.
Machine learning models can now perform tasks that were once thought
to require human intelligence. From image recognition to natural language
processing, AI systems are becoming increasingly sophisticated.
However, challenges remain in areas like interpretability and bias.
Researchers continue to work on making AI more transparent and fair.
"""

summary = summarizer(article, max_length=50, min_length=25, do_sample=False)
print(summary[0]['summary_text'])

# Applications:
# - News aggregation
# - Document summarization
# - Meeting notes
```

### 5. Machine Translation

```python
from transformers import pipeline

translator = pipeline("translation_en_to_fr", model="Helsinki-NLP/opus-mt-en-fr")

texts = [
    "Hello, how are you?",
    "Machine learning is fascinating"
]

translations = translator(texts)
for text, translation in zip(texts, translations):
    print(f"{text} → {translation['translation_text']}")

# Applications:
# - Real-time translation
# - Subtitle generation
# - Multilingual content
```

### 6. Text Generation

```python
from transformers import pipeline

generator = pipeline("text-generation", model="gpt2")

prompt = "The future of artificial intelligence"

outputs = generator(
    prompt,
    max_length=100,
    num_return_sequences=3,
    temperature=0.8
)

for i, output in enumerate(outputs):
    print(f"\nGeneration {i+1}:")
    print(output['generated_text'])

# Applications:
# - Content creation
# - Chatbots
# - Code generation
# - Creative writing
```

---

## 🛠️ Practical Projects

### Project 1: Sentiment Analysis API

```python
from flask import Flask, request, jsonify
from transformers import pipeline

app = Flask(__name__)
sentiment_analyzer = pipeline("sentiment-analysis")

@app.route('/analyze', methods=['POST'])
def analyze():
    data = request.json
    text = data.get('text', '')
    
    if not text:
        return jsonify({'error': 'No text provided'}), 400
    
    result = sentiment_analyzer(text)[0]
    
    return jsonify({
        'text': text,
        'sentiment': result['label'],
        'confidence': result['score']
    })

if __name__ == '__main__':
    app.run(debug=True)

# Test:
# curl -X POST http://localhost:5000/analyze \
#      -H "Content-Type: application/json" \
#      -d '{"text": "I love this product!"}'
```

### Project 2: Chatbot with Context

```python
from transformers import AutoModelForCausalLM, AutoTokenizer
import torch

class Chatbot:
    def __init__(self, model_name="microsoft/DialoGPT-medium"):
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModelForCausalLM.from_pretrained(model_name)
        self.chat_history_ids = None
    
    def chat(self, user_input):
        # Encode user input
        new_input_ids = self.tokenizer.encode(
            user_input + self.tokenizer.eos_token,
            return_tensors='pt'
        )
        
        # Append to chat history
        if self.chat_history_ids is not None:
            bot_input_ids = torch.cat([self.chat_history_ids, new_input_ids], dim=-1)
        else:
            bot_input_ids = new_input_ids
        
        # Generate response
        self.chat_history_ids = self.model.generate(
            bot_input_ids,
            max_length=1000,
            pad_token_id=self.tokenizer.eos_token_id,
            temperature=0.7,
            top_p=0.9
        )
        
        # Decode response
        response = self.tokenizer.decode(
            self.chat_history_ids[:, bot_input_ids.shape[-1]:][0],
            skip_special_tokens=True
        )
        
        return response
    
    def reset(self):
        self.chat_history_ids = None

# Use
bot = Chatbot()

while True:
    user_input = input("You: ")
    if user_input.lower() == 'quit':
        break
    if user_input.lower() == 'reset':
        bot.reset()
        continue
    
    response = bot.chat(user_input)
    print(f"Bot: {response}")
```

### Project 3: Document Similarity Search

```python
from sentence_transformers import SentenceTransformer, util
import numpy as np

class DocumentSearchEngine:
    def __init__(self):
        self.model = SentenceTransformer('all-MiniLM-L6-v2')
        self.documents = []
        self.embeddings = None
    
    def add_documents(self, documents):
        self.documents.extend(documents)
        new_embeddings = self.model.encode(documents, convert_to_tensor=True)
        
        if self.embeddings is None:
            self.embeddings = new_embeddings
        else:
            self.embeddings = torch.cat([self.embeddings, new_embeddings])
    
    def search(self, query, top_k=5):
        query_embedding = self.model.encode(query, convert_to_tensor=True)
        
        # Calculate cosine similarity
        similarities = util.cos_sim(query_embedding, self.embeddings)[0]
        
        # Get top k results
        top_results = torch.topk(similarities, k=min(top_k, len(self.documents)))
        
        results = []
        for score, idx in zip(top_results.values, top_results.indices):
            results.append({
                'document': self.documents[idx],
                'score': score.item()
            })
        
        return results

# Use
search_engine = DocumentSearchEngine()

documents = [
    "Python is a programming language",
    "Machine learning is a subset of AI",
    "Deep learning uses neural networks",
    "Natural language processing handles text",
    "Computer vision deals with images"
]

search_engine.add_documents(documents)

# Search
query = "What is NLP?"
results = search_engine.search(query, top_k=3)

print(f"Query: {query}\n")
for i, result in enumerate(results):
    print(f"{i+1}. {result['document']}")
    print(f"   Score: {result['score']:.3f}\n")
```

### Project 4: Text Summarizer with GUI

```python
import streamlit as st
from transformers import pipeline

st.title("📝 Text Summarizer")

# Load model
@st.cache_resource
def load_summarizer():
    return pipeline("summarization", model="facebook/bart-large-cnn")

summarizer = load_summarizer()

# Input
text = st.text_area("Enter text to summarize:", height=200)

# Controls
col1, col2 = st.columns(2)
with col1:
    max_length = st.slider("Max summary length", 30, 200, 100)
with col2:
    min_length = st.slider("Min summary length", 10, 100, 30)

# Summarize button
if st.button("Summarize"):
    if text:
        with st.spinner("Summarizing..."):
            summary = summarizer(text, max_length=max_length, 
                                 min_length=min_length, do_sample=False)
            
            st.subheader("Summary:")
            st.write(summary[0]['summary_text'])
            
            # Stats
            st.info(f"Original: {len(text.split())} words | "
                    f"Summary: {len(summary[0]['summary_text'].split())} words | "
                    f"Reduction: {100 - len(summary[0]['summary_text'].split())/len(text.split())*100:.1f}%")
    else:
        st.warning("Please enter some text!")

# Run: streamlit run app.py
```

---

## 🔬 Advanced Topics

### 1. Zero-Shot Classification

```python
from transformers import pipeline

classifier = pipeline("zero-shot-classification",
                      model="facebook/bart-large-mnli")

text = "I just bought a new laptop and it's amazing!"

# No training on these labels!
candidate_labels = ["technology", "food", "sports", "politics", "entertainment"]

result = classifier(text, candidate_labels)

print(f"Text: {text}\n")
for label, score in zip(result['labels'], result['scores']):
    print(f"{label}: {score:.3f}")

# technology: 0.953 ✅
# entertainment: 0.024
# sports: 0.012
# ...
```

### 2. Few-Shot Learning with GPT

```python
def few_shot_classify(text, examples):
    """
    examples = [
        ("I love this!", "positive"),
        ("This is terrible", "negative"),
        ...
    ]
    """
    prompt = "Classify sentiment:\n\n"
    
    # Add examples
    for example_text, label in examples:
        prompt += f'Text: "{example_text}"\nSentiment: {label}\n\n'
    
    # Add test case
    prompt += f'Text: "{text}"\nSentiment:'
    
    # Use GPT
    response = openai.ChatCompletion.create(
        model="gpt-3.5-turbo",
        messages=[{"role": "user", "content": prompt}]
    )
    
    return response.choices[0].message.content.strip()
```

### 3. Multi-Modal Learning (Text + Images)

```python
from transformers import CLIPProcessor, CLIPModel

# CLIP: Connects vision and language!
model = CLIPModel.from_pretrained("openai/clip-vit-base-patch32")
processor = CLIPProcessor.from_pretrained("openai/clip-vit-base-patch32")

# Load image
from PIL import Image
image = Image.open("photo.jpg")

# Text descriptions
texts = ["a photo of a cat", "a photo of a dog", "a photo of a bird"]

# Process
inputs = processor(text=texts, images=image, return_tensors="pt", padding=True)

# Get similarity
outputs = model(**inputs)
logits_per_image = outputs.logits_per_image
probs = logits_per_image.softmax(dim=1)

# Results
for text, prob in zip(texts, probs[0]):
    print(f"{text}: {prob:.3f}")

# Applications:
# - Image search with text
# - Visual question answering
# - Image captioning
```

### 4. Retrieval-Augmented Generation (RAG)

```python
from langchain.embeddings import HuggingFaceEmbeddings
from langchain.vectorstores import FAISS
from langchain.chains import RetrievalQA
from langchain.llms import OpenAI

# Step 1: Create knowledge base
documents = [
    "Python is a programming language",
    "Machine learning uses algorithms to learn from data",
    "Neural networks are inspired by the human brain"
]

# Step 2: Create embeddings
embeddings = HuggingFaceEmbeddings()
vector_store = FAISS.from_texts(documents, embeddings)

# Step 3: Create QA chain
llm = OpenAI(temperature=0)
qa_chain = RetrievalQA.from_chain_type(
    llm=llm,
    retriever=vector_store.as_retriever()
)

# Step 4: Ask questions
question = "What is machine learning?"
answer = qa_chain.run(question)
print(answer)

# RAG = Retrieval (find relevant docs) + Generation (create answer)
# More accurate than pure generation!
```

---

## 📚 Resources for Learning More

**Courses:**
- Stanford CS224N (NLP with Deep Learning)
- fast.ai NLP Course
- Hugging Face NLP Course (Free!)

**Books:**
- "Speech and Language Processing" - Jurafsky & Martin
- "Natural Language Processing with Python" - Bird, Klein, Loper
- "Transformers for Natural Language Processing" - Denis Rothman

**Libraries:**
- Hugging Face Transformers
- spaCy
- NLTK
- Gensim
- LangChain

**Datasets:**
- GLUE Benchmark
- SQuAD (Question Answering)
- IMDB Reviews
- Common Crawl
- The Pile

---

**You now have comprehensive knowledge of NLP! 🎉**

Next: [Learning Strategies →](03-learning-strategies.md)
