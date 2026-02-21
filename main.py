# ============================================
# POLARIS – Mini Autonomous Policy Intelligence Agent
# Main Execution Script
# ============================================

import pandas as pd

# Data Processing
from data.preprocess import clean_text

# ML Components
from models.sentiment import SentimentModel
from models.topic_model import TopicEngine
from models.embedding import EmbeddingEngine

# Vector Store
from vectorstore.faiss_store import FAISSStore

# RAG Generator
from rag.generator import Generator
# Agent Tools and Orchestrator
from agent.tools import SentimentTool, TopicTool, RAGTool
from agent.orchestrator import PolicyAgent
# Reporting
from reporting.executive_report import generate_report
# ============================================
# 1. DATA LOADING
# ============================================
print("Loading dataset...")

# Load Sentiment140 dataset (offline proxy for Twitter/X)
df = pd.read_csv("sentiment140.csv", encoding="latin-1", header=None)

# Assign proper column names
df.columns = ["sentiment", "id", "date", "query", "user", "text"]

print("Total original rows:", len(df))


# ============================================
# 2. POLICY KEYWORD FILTERING
# ============================================

# Policy-related keyword cluster (Privacy & Data theme)
keywords = [
    "privacy",
    "data",
    "breach",
    "leak",
    "security",
    "surveillance",
    "tracking",
    "confidential",
    "information",
    "hack"
]

# Create regex pattern for multi-keyword OR filtering
pattern = "|".join(keywords)

# Filter dataset using policy keywords
df = df[df["text"].str.contains(pattern, case=False, na=False)]

# Limit dataset size to 10,000 rows (assignment constraint)
df = df.head(10000)

print("Rows after filtering:", len(df))


# ============================================
# 3. TEXT CLEANING
# ============================================

# Apply basic preprocessing (lowercase, remove noise)
df["cleaned"] = df["text"].apply(clean_text)

print("\nCleaned text sample:")
print(df["cleaned"].head())

# Prepare training data
texts = df["cleaned"].tolist()
labels = df["sentiment"].tolist()

# Inspect class distribution
print("Count Negative:", labels.count(0))
print("Count Positive:", labels.count(4))


# ============================================
# 4. SENTIMENT ANALYSIS
# ============================================

print("\nTraining sentiment model (TF-IDF + Logistic Regression)...")

model = SentimentModel()
model.train(texts, labels)

# Predict sentiment on full filtered dataset
predictions = model.predict(texts)

print("Sample predictions:", predictions[:10])

# Calculate sentiment distribution
total = len(predictions)
positive = sum(1 for p in predictions if p == 4)
negative = sum(1 for p in predictions if p == 0)

print("\nSentiment Distribution:")
print("Positive %:", round((positive / total) * 100, 2))
print("Negative %:", round((negative / total) * 100, 2))

print("Unique original labels:", set(labels))


# ============================================
# 5. TOPIC MODELING (LDA)
# ============================================

print("\nRunning Topic Modeling...")

topic_engine = TopicEngine(n_topics=3)
topic_engine.fit(texts)

topics = topic_engine.get_topics()

# Display extracted topics with top keywords
for i, topic in enumerate(topics):
    print(f"\nTopic {i+1}:")
    print(", ".join(topic))


# ============================================
# 6. EMBEDDINGS + VECTOR DATABASE (FAISS)
# ============================================

print("\nBuilding Embeddings...")

# Generate semantic embeddings for tweets
embedder = EmbeddingEngine()
embeddings = embedder.encode(texts)

print("Embedding shape:", embeddings.shape)

# Build FAISS vector index
store = FAISSStore(embeddings.shape[1])

# Store original cleaned texts (can switch to df["text"] for richer context)
store.add(embeddings, df["text"].tolist())

print("FAISS index built successfully.")


# ============================================
# 7. SEMANTIC RETRIEVAL
# ============================================

# Example analytical query
query = "concerns about data privacy"

query_embedding = embedder.encode([query])

# Retrieve top-K semantically similar tweets
results = store.search(query_embedding, k=10)

print("\nTop 10 Semantic Results:")
for r in results:
    print("-", r)


# ============================================
# 8. RETRIEVAL-AUGMENTED GENERATION (RAG)
# ============================================

print("\nRunning RAG Generation...")

# Initialize generator (distilgpt2 or FLAN-T5 depending on your setup)
generator = Generator()

# Combine retrieved results as context
context = "\n".join(results)

question = "What are public concerns about privacy?"

# Generate grounded answer
answer = generator.generate(context, question)

print("\nRAG Answer:")
print(answer)   
# ============================================
# 9. AGENT ORCHESTRATION
# ============================================

print("\nInitializing Policy Agent...")

sentiment_tool = SentimentTool()
topic_tool = TopicTool()
rag_tool = RAGTool()

agent = PolicyAgent(sentiment_tool, topic_tool, rag_tool)

agent_context = {
    "predictions": predictions,
    "topics": topics,
    "generator": generator,
    "retrieval_context": context
}

print("\nAgent Sentiment Response:")
print(agent.route("show sentiment summary", agent_context))

print("\nAgent Topic Response:")
print(agent.route("explore topics", agent_context))

print("\nAgent Q&A Response:")
print(agent.route("What risks are emerging?", agent_context))  
# ============================================
# 10. EXECUTIVE REPORT
# ============================================

print("\nGenerating Executive Report...")

sentiment_summary = sentiment_tool.run(predictions)

report = generate_report(
    policy_theme="Privacy & Data Governance",
    sentiment_summary=sentiment_summary,
    topics=topics,
    example_text=df["text"].iloc[0]
)

print(report)