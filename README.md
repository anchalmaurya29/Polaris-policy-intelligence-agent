# POLARIS – Mini Autonomous Policy Intelligence Agent

## Overview

POLARIS is a lightweight AI-driven Policy Intelligence Agent designed to analyze public discourse around policy themes using offline Twitter proxy data (Sentiment140).

The system demonstrates:

- Data filtering & preprocessing
- Sentiment classification
- Topic modeling
- Embeddings & vector database
- Retrieval-Augmented Generation (RAG)
- Agent tool orchestration
- Executive intelligence reporting

The emphasis is architectural clarity and reasoning, not scale.

---

## Architecture

Sentiment140 CSV  
↓  
Keyword Filtering & Cleaning  
↓  
TF-IDF + Logistic Regression (Sentiment)  
LDA Topic Modeling  
Sentence Embeddings (MiniLM)  
↓  
FAISS Vector Store  
↓  
RAG Generator (distilgpt2)  
↓  
Policy Agent Router  
↓  
Executive Intelligence Report  

---

## System Components

### 1. Data Processing
- Filtered using multi-keyword policy cluster
- Limited to 10,000 samples
- Basic cleaning (URL, mentions, special characters)

### 2. Sentiment Analysis
- TF-IDF vectorization
- Logistic Regression classifier
- Balanced class weighting

### 3. Topic Modeling
- Latent Dirichlet Allocation (LDA)
- Top 3 interpretable policy themes

### 4. Embeddings & Retrieval
- SentenceTransformer (MiniLM)
- FAISS vector database
- Top-K semantic retrieval

### 5. RAG Layer
- distilgpt2 lightweight generator
- Context grounded response

### 6. Agent Layer
Single agent routes between:
- Sentiment summary
- Topic exploration
- RAG Q&A

### 7. Executive Report
Auto-generated intelligence brief including:
- Sentiment distribution
- Narrative themes
- Risk insight
- Confidence score

---

## Setup Instructions
1. Create virtual environment:
```bash
python -m venv venv
venv\Scripts\activate
2. Install dependencies:
pip install -r requirements.txt
3. Run the system:
python main.py
## Design Decisions

- Offline dataset used to simulate Twitter/X
- Classical ML chosen for interpretability
- Lightweight LLM used to demonstrate RAG without overbuilding
- Modular architecture for clarity and evaluation transparency
## Dataset

The Sentiment140 dataset is not included in this repository due to GitHub file size limits.

Download it from:
https://www.kaggle.com/datasets/kazanova/sentiment140

Place `sentiment140.csv` in the project root before running `main.py`.