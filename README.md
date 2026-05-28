# Naive RAG HR FAQ Assistant

## Problem Statement

Employees often need to search through lengthy HR policy documents to find answers related to leave policies, work-from-home rules, probation periods, reimbursements, and other company guidelines.

Manually reading large PDFs is time-consuming and inefficient.

This project solves that problem by building a simple AI-powered HR assistant that can understand PDF documents and answer user questions conversationally.

---

## Solution

This project implements a **Naive RAG (Retrieval-Augmented Generation)** pipeline using:

* PDF text extraction
* Chunking
* Embedding generation
* Semantic similarity search using FAISS
* LLM-based answer generation using FLAN-T5

The system retrieves the most relevant chunks from the uploaded PDF and uses them as context for generating answers.

---

## How It Works

1. Upload HR policy PDF
2. Extract text from PDF
3. Split text into smaller chunks
4. Generate embeddings using Sentence Transformers
5. Store embeddings in FAISS vector database
6. Convert user query into embedding
7. Retrieve top relevant chunks
8. Pass retrieved context to FLAN-T5
9. Generate final answer

---

## Tech Stack

* Python
* Streamlit
* FAISS
* Sentence Transformers
* Hugging Face Transformers
* PyPDF2

---

## Features

* Upload custom PDF documents
* Semantic search using embeddings
* Conversational HR assistant
* Real-time question answering
* Streamlit-based UI

---

## Example Questions

* What all Job roles do company have?
* Is work from home allowed?
* What is the probation period?
* Are interns eligible for benefits?

---

## Learning Outcomes

Through this project, I learned:

* Fundamentals of RAG pipelines
* Vector embeddings and semantic similarity
* FAISS vector databases
* Prompt engineering
* Streamlit application deployment
* End-to-end GenAI workflow

---

## Run Locally

```bash
pip install -r requirements.txt
python -m streamlit run naive_rag.py
```

---

## Future Improvements

* Better chunking strategies
* Conversational memory
* Better model selection this one is not accurate
* Hybrid search (BM25 + Vector Search)
* Advanced RAG pipeline using LangChain
* Deployment on Hugging Face / Render / AWS
