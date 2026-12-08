import gc
import hashlib
import re
from pathlib import Path

import streamlit as st
import pymupdf
import numpy as np
from huggingface_hub import hf_hub_download
from llama_cpp import Llama
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


# ============================================================
# CONFIGURATION
# ============================================================

st.set_page_config(
    page_title="Amharic Legal Document Assistant",
    page_icon="⚖️",
    layout="wide",
)

# Small, CPU-friendly, instruction-tuned multilingual model.
# GGUF Q4 quantization keeps the model file around a few hundred MB.
MODEL_REPO = "bartowski/google_gemma-3-270m-it-qat-GGUF"
MODEL_FILE = "gemma-3-270m-it-qat-Q4_K_M.gguf"

N_CTX = 2048
N_THREADS = 2
MAX_NEW_TOKENS = 180

CHUNK_WORDS = 170
CHUNK_OVERLAP = 30
TOP_K = 4
MAX_CONTEXT_CHARS = 4200

st.markdown(
    """
    <style>
    .stApp { background-color: #fbfcfe; }
    .block-container { max-width: 1100px; padding-top: 1.8rem; }
    .main-title {
        color: #17345c !important;
        font-size: 2rem;
        font-weight: 750;
        margin-bottom: .2rem;
    }
    .subtitle {
        color: #526174 !important;
        font-size: 1rem;
        margin-bottom: 1.2rem;
    }
    .answer-box {
        background: #eef5ff !important;
        color: #172b4d !important;
        border: 1px solid #c8d9f0;
        border-left: 5px solid #2864b4;
        border-radius: 10px;
        padding: 18px 20px;
        line-height: 1.9;
        font-size: 1.04rem;
        overflow-wrap: anywhere;
    }
    .answer-box, .answer-box p, .answer-box span, .answer-box div {
        color: #172b4d !important;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


# ============================================================
# MODEL DOWNLOAD AND LOADING
# ============================================================

@st.cache_resource(show_spinner="Downloading the compact language model...")
def download_model():
    return hf_hub_download(
        repo_id=MODEL_REPO,
        filename=MODEL_FILE,
    )


@st.cache_resource(show_spinner="Loading the Amharic-capable language model...")
def get_llm():
    model_path = download_model()

    # CPU-only inference. A short context and small batch reduce RAM use.
    return Llama(
        model_path=model_path,
        n_ctx=N_CTX,
        n_threads=N_THREADS,
        n_batch=128,
