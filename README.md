# 📘 Word Embeddings Study Notebook

## 🧠 Project Overview

This project is a comprehensive, in-depth dive of **word embeddings**, focusing on:

- Understanding semantic representations of words using vectors
- Measuring similarity between words
- Solving analogy tasks using vector arithmetic
- Identifying and mitigating bias in embeddings

---

## 🎯 Learning Objectives

By working through this project, you will:

- Understand how **word embeddings** represent meaning
- Implement **cosine similarity** from scratch
- Solve **word analogy problems** using vector operations
- Analyze **bias in embeddings**
- Apply **debiasing techniques**:
  - Neutralization
  - Equalization

---

## 📂 Project Structure

```text
├── data/
│ └── glove.6B.50d.txt # Pre-trained GloVe embeddings (50D)
├── w2v_utils.py # Utility functions for loading embeddings
├── Operations_on_Word_Vectors.ipynb # Main notebook
└── README.md # Project documentation
```

---

## 📊 Core Concepts Covered

### 1. Word Embeddings

- Words are represented as vectors in $( \mathbb{R}^n $)
- Semantic similarity is encoded as geometric proximity
- Pre-trained embeddings used: **GloVe (50-dimensional)**

---

### 2. Cosine Similarity

#### Formula:

$$
\text{cosine\_similarity}(u, v) = \frac{u \cdot v}{$|u$| $|v$|}
$$

#### Key Idea:

- Measures **angle between vectors**, not magnitude
- Used to quantify semantic similarity

---

### 3. Word Analogies

#### Problem:

$$
a : b :: c : d
$$

#### Vector Relationship:

$$
v_b - v_a \approx v_d - v_c
$$

#### Solution Strategy:

- Compute transformation $( v_b - v_a $)
- Apply to $( v_c $)
- Find closest match using cosine similarity

---

### 4. Bias in Word Embeddings

#### Gender Direction:

$$
g = v_{\text{woman}} - v_{\text{man}}
$$

#### Observation:

- Embeddings reflect societal biases present in training data
- Neutral words may have unintended gender associations

---

### 5. Neutralization

#### Goal:

Remove bias from neutral words

#### Formula:

$$
e_{\text{bias}} = \frac{e \cdot g}{$|g$|^2} g
$$

$$
e_{\text{debiased}} = e - e_{\text{bias}}
$$

---

### 6. Equalization

#### Goal:

Ensure gendered word pairs are symmetric

#### Key Steps:

1. Compute mean vector
2. Decompose into bias and orthogonal components
3. Adjust bias components symmetrically
4. Reconstruct embeddings

---

## ⚙️ Setup Instructions

### 1. Install Dependencies

```bash
pip install numpy
```

### 2. Download GloVe Embeddings

- Download from: https://nlp.stanford.edu/projects/glove/
- Place file in:
  `data/glove.6B.50d.txt`

## 🚀 Key Insights

- Word embeddings encode **semantic meaning geometrically**
- Relationships between words are **linear transformations**
- Bias is **inherent in data-driven models**
- Mathematical operations can **mitigate bias**

---

## ⚠️ Limitations

- Bias removal is **not perfect**
- Gender direction is defined using limited examples (e.g., _man/woman_)
- Embeddings are **context-independent** (unlike modern models such as BERT)

---

## 🔮 Future Extensions

- Use **contextual embeddings** (e.g., BERT, GPT)
- Improve bias direction using **multiple word pairs**
- Visualize embeddings using **PCA / t-SNE**
- Apply embeddings to **downstream NLP tasks**

---

## 📚 References

- **GloVe**: Pennington, Socher, Manning
- **Debiasing**: Bolukbasi et al., 2016
- Stanford NLP: https://nlp.stanford.edu/

---

## 📝 Final Notes

This project is designed as a **deep learning reference notebook**, not just an implementation.

### Focus Areas:

- Understanding the **geometry of embeddings**
- Interpreting **vector operations**
- Recognizing **limitations and ethical implications**
