---
title: Amharic Legal Knowledge Assistant
emoji: ⚖️
colorFrom: cyan
colorTo: blue
sdk: streamlit
sdk_version: 1.45.0
app_file: app.py
pinned: false
---

# Amharic Legal Knowledge Assistant

A Gradio research demonstration that answers Amharic legal questions using uploaded PDF documents and Retrieval-Augmented Generation (RAG).

## Models

- **Embedding model:** `sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2`
- **Generation model:** [`rasyosef/Llama-3.2-400M-Amharic-Instruct`](https://huggingface.co/rasyosef/Llama-3.2-400M-Amharic-Instruct)
- **Vector search:** FAISS inner-product search over normalized sentence embeddings (cosine similarity).

## How to use

1. Upload one or more searchable PDF legal documents.
2. Select **Build Document Index** and wait for indexing to finish.
3. Enter a legal question in Amharic and press **ላክ**.
4. Expand **Retrieved document sources** to inspect the source file, page, similarity score, and retrieved text used for the latest answer.

The document index is session-specific and is built from the PDFs uploaded in the current session. Scanned/image-only PDFs require OCR before they can be indexed.

## Pipeline

PDF extraction → text cleaning → sentence-aware chunking → multilingual embeddings → FAISS retrieval → Amharic response generation.

## Disclaimer

This is an experimental research demonstration, not a substitute for advice from a qualified legal professional. Generated answers may be incomplete or incorrect. Verify all information against the original legal documents.
