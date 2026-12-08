import os
import re
import uuid
import tempfile
from typing import Any, Dict, List

import streamlit as st
import faiss
import numpy as np
import pymupdf  # PyMuPDF
import torch
from sentence_transformers import SentenceTransformer
from transformers import AutoTokenizer, AutoModelForCausalLM


# ============================================================
# CONFIGURATION
# ============================================================

EMBEDDINGS_MODEL = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
GENERATION_MODEL = "rasyosef/Llama-3.2-400M-Amharic-Instruct"
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
CPU_THREADS = max(1, min(4, os.cpu_count() or 1))
if DEVICE == "cpu":
    try:
        torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", CPU_THREADS)))
    except RuntimeError:
        pass  # Streamlit reruns the script; the thread count can only be set once.

os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")

CHUNK_SIZE = 200          # approximate word count (small model: keep chunks short)
CHUNK_OVERLAP = 40        # approximate word overlap
TOP_K = 3
DEFAULT_MIN_SCORE = 0.30  # below this, retrieval is treated as "not found"
MAX_GEN_TOKENS = 256
MAX_CONTEXT_CHARS = 4500
LABEL_ONLY = {"አዎንታዊ","አሉታዊ","ገለልተኛ","አዎ","አይ"}  # sentiment/yes-no labels = not a real answer
NOT_FOUND = "በተጫኑት ሰነዶች ውስጥ ለዚህ ጥያቄ ተዛማጅ መረጃ አልተገኘም።"

st.set_page_config(
    page_title="Amharic Legal RAG Assistant",
    page_icon="⚖️",
    layout="wide",
)


# ============================================================
# LAZY, CACHED MODEL LOADING (shared across sessions, loaded once)
# ============================================================

@st.cache_resource(show_spinner="Loading multilingual embedding model (first run downloads it)...")
def get_embedder():
    return SentenceTransformer(EMBEDDINGS_MODEL, device=DEVICE)


@st.cache_resource(show_spinner="Loading the Amharic answer-generation model (first question only)...")
def get_generator():
    tokenizer = AutoTokenizer.from_pretrained(GENERATION_MODEL, use_fast=True)
    dtype = torch.float16 if DEVICE == "cuda" else torch.float32
    load_kwargs = {"torch_dtype": dtype, "low_cpu_mem_usage": True}
    if DEVICE == "cuda":
        load_kwargs["device_map"] = "auto"
    model = AutoModelForCausalLM.from_pretrained(GENERATION_MODEL, **load_kwargs)
    if DEVICE == "cpu":
        model.to("cpu")
    model.eval()
    return tokenizer, model


# ============================================================
# PDF EXTRACTION AND TEXT CHUNKING
# ============================================================

def clean_text(text: str) -> str:
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = re.sub(r"[\x00-\x08\x0B\x0C\x0E-\x1F]", " ", text)
    return re.sub(r"\s+", " ", text).strip()


def extract_text_from_pdf(pdf_path: str) -> List[Dict[str, Any]]:
    pages = []
    with pymupdf.open(pdf_path) as document:
        for page_number, page in enumerate(document, start=1):
            text = clean_text(page.get_text("text"))
            if text:
                pages.append({
                    "page": page_number,
                    "text": text,
                    "source_file": os.path.basename(pdf_path)
                })
    return pages


def sentence_split_amharic(text: str) -> List[str]:
    return [part.strip() for part in re.split(r"(?<=[።፤!?\n])\s+", text) if part.strip()]


def chunk_text(pages: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    chunks = []
    for page in pages:
        sentences = sentence_split_amharic(page["text"])
        start = 0
        while start < len(sentences):
            selected = []
            word_count = 0
            end = start

            while end < len(sentences):
                sentence_words = len(sentences[end].split())
                if selected and word_count + sentence_words > CHUNK_SIZE:
                    break
                selected.append(sentences[end])
                word_count += sentence_words
                end += 1
                if word_count >= CHUNK_SIZE:
                    break

            if selected:
                chunks.append({
                    "id": str(uuid.uuid4()),
                    "text": " ".join(selected),
                    "source": page["source_file"],
                    "page": page["page"]
                })

            if end >= len(sentences):
                break

            next_start = end
            overlap_words = 0
            while next_start > start and overlap_words < CHUNK_OVERLAP:
                next_start -= 1
                overlap_words += len(sentences[next_start].split())
            start = max(start + 1, next_start)

    return chunks


# ============================================================
# EMBEDDINGS AND FAISS RETRIEVAL
# ============================================================

def embed_texts(embedder, texts, progress=None, progress_start=0.0, progress_end=1.0,
                description="Generating embeddings") -> np.ndarray:
    if not texts:
        raise ValueError("There is no text to encode.")

    batch_size = 64 if DEVICE == "cuda" else 32
    batches = []
    total_batches = (len(texts) + batch_size - 1) // batch_size
    for batch_number, start in enumerate(range(0, len(texts), batch_size), start=1):
        batch = texts[start:start + batch_size]
        encoded = embedder.encode(
            batch,
            batch_size=batch_size,
            show_progress_bar=False,
            convert_to_numpy=True,
            normalize_embeddings=True
        )
        batches.append(np.asarray(encoded, dtype=np.float32))
        if progress is not None:
            fraction = batch_number / total_batches
            current = progress_start + (progress_end - progress_start) * fraction
            progress(current, f"{description}: batch {batch_number}/{total_batches}")

    return np.ascontiguousarray(np.concatenate(batches, axis=0), dtype=np.float32)


def build_faiss_store(embedder, chunks, progress=None) -> Dict[str, Any]:
    if not chunks:
        raise ValueError("No readable text was found in the uploaded PDFs.")

    texts = [chunk["text"] for chunk in chunks]
    vectors = embed_texts(embedder, texts, progress=progress, progress_start=0.52,
                          progress_end=0.94, description="Creating document embeddings")
    if progress is not None:
        progress(0.96, "Creating FAISS similarity-search index...")

    # Flat inner-product search is exact cosine similarity because vectors are normalized.
    index = faiss.IndexFlatIP(vectors.shape[1])
    index.add(vectors)
    return {"index": index, "metadata": chunks, "count": len(chunks)}


# ============================================================
# AMHARIC LLAMA GENERATION
# ============================================================

def construct_prompt(query: str, retrieved: List[Dict[str, Any]]) -> str:
    context_parts = []
    used_chars = 0

    for i, result in enumerate(retrieved, start=1):
        meta = result["meta"]
        part = (
            f"[ምንጭ {i} | ፋይል: {meta['source']} | ገፅ: {meta['page']} | "
            f"ተዛማጅነት: {result['score']:.3f}]\n{meta['text']}"
        )
        remaining = MAX_CONTEXT_CHARS - used_chars
        if remaining <= 0:
            break
        context_parts.append(part[:remaining])
        used_chars += len(part)

    context = "\n\n---\n\n".join(context_parts)
    return (
        f"አውድ:\n{context}\n\n"
        f"ጥያቄ: {query}\n\n"
        "ከላይ ባለው አውድ ብቻ በመመርኮዝ ለጥያቄው በአማርኛ በአንድ ወይም በሁለት ሙሉ ዓረፍተ ነገር ይመልሱ። "
        "መልሱ በአውዱ ውስጥ ከሌለ \"መረጃው በሰነዱ ውስጥ አልተገኘም\" ይበሉ። ይህ ጥያቄ-መልስ ተግባር እንጂ የስሜት ትንተና አይደለም።\n\n"
        "መልስ:"
    )


def generate_answer(tokenizer, generator_model, prompt: str) -> str:
    messages = [
        {
            "role": "system",
            "content": "እርስዎ በአማርኛ የሚመልሱ የሕግ ሰነዶች ጥያቄ-መልስ ረዳት ነዎት። ሁልጊዜ ሙሉ ዓረፍተ ነገር ይመልሱ። በተሰጠው አውድ ላይ ብቻ ይመስረቱ፤ መረጃ አትፍጠሩ።"
        },
        {"role": "user", "content": prompt}
    ]

    try:
        model_inputs = tokenizer.apply_chat_template(
            messages,
            tokenize=True,
            add_generation_prompt=True,
            return_dict=True,
            return_tensors="pt"
        )
    except Exception:
        plain_prompt = (
            f"<|im_start|>user\n{messages[0]['content']}\n\n{prompt}<|im_end|>\n"
            "<|im_start|>assistant\n"
        )
        model_inputs = tokenizer(plain_prompt, return_tensors="pt")

    model_device = next(generator_model.parameters()).device
    model_inputs = {key: value.to(model_device) for key, value in model_inputs.items()}

    with torch.inference_mode():
        output_ids = generator_model.generate(
            **model_inputs,
            max_new_tokens=MAX_GEN_TOKENS,
            do_sample=False,
            use_cache=True,
            repetition_penalty=1.05,
            pad_token_id=tokenizer.eos_token_id,
            eos_token_id=tokenizer.eos_token_id
        )

    input_length = model_inputs["input_ids"].shape[1]
    answer = tokenizer.decode(output_ids[0][input_length:], skip_special_tokens=True).strip()
    return answer or "ይቅርታ፣ መልስ ማመንጨት አልተቻለም።"


# ============================================================
# STREAMLIT HELPERS
# ============================================================

class Progress:
    """Callable progress(fraction, description) backed by a Streamlit progress bar."""
    def __init__(self, container):
        self.bar = container.progress(0.0)
        self.text = container.empty()

    def __call__(self, fraction: float, desc: str = ""):
        self.bar.progress(min(max(float(fraction), 0.0), 1.0))
        self.text.caption(desc)

    def clear(self):
        self.bar.empty()
        self.text.empty()


def build_index(uploaded_files, container):
    progress = Progress(container)
    progress(0.02, "Preparing embedding model...")
    embedder = get_embedder()

    all_pages = []
    total = len(uploaded_files)
    with tempfile.TemporaryDirectory() as tmp:
        for i, up in enumerate(uploaded_files):
            path = os.path.join(tmp, os.path.basename(up.name))
            with open(path, "wb") as f:
                f.write(up.getbuffer())
            progress(0.05 + 0.30 * (i / total), f"Extracting PDF {i + 1}/{total}: {up.name}")
            extracted = extract_text_from_pdf(path)
            all_pages.extend(extracted)
            progress(0.05 + 0.30 * ((i + 1) / total), f"Extracted {len(extracted)} text pages from PDF {i + 1}/{total}")

    if not all_pages:
        raise ValueError("No selectable text was found. Scanned/image-only PDFs need OCR before indexing.")

    progress(0.40, f"Cleaning and splitting text from {len(all_pages)} pages...")
    chunks = chunk_text(all_pages)
    if not chunks:
        raise ValueError("No readable text chunks were created. Scanned/image-only PDFs need OCR before indexing.")

    progress(0.50, f"Prepared {len(chunks)} text chunks. Starting embeddings...")
    store = build_faiss_store(embedder, chunks, progress=progress)
    progress(1.0, "Document index completed successfully")
    store["summary"] = (f"{total} PDF(s) · {len(all_pages)} pages · {len(chunks)} chunks\n\n"
                        f"Files: {', '.join(up.name for up in uploaded_files)}")
    progress.clear()
    return store


def extractive_answer(embedder, question, retrieved, n=2):
    """Fallback: the sentences of the best passage that are closest to the question."""
    sents = sentence_split_amharic(retrieved[0]["meta"]["text"])
    if len(sents) <= n:
        return " ".join(sents)
    q = embed_texts(embedder, [question])
    v = embed_texts(embedder, sents)
    top = sorted(np.argsort(-(v @ q.T).ravel())[:n])
    return " ".join(sents[i] for i in top)


def answer_question(question: str, store: Dict[str, Any], container, min_score: float = DEFAULT_MIN_SCORE):
    progress = Progress(container)
    embedder = get_embedder()

    progress(0.10, "Encoding your question...")
    query_vector = embed_texts(embedder, [question])
    progress(0.30, "Searching the FAISS document index...")
    k = min(TOP_K, store["index"].ntotal)
    scores, indices = store["index"].search(query_vector, k)
    retrieved = [
        {"meta": store["metadata"][idx], "score": float(score)}
        for score, idx in zip(scores[0].tolist(), indices[0].tolist()) if idx >= 0
    ]
    rows = [
        {"#": i, "Source file": r["meta"]["source"], "Page": r["meta"]["page"],
         "Similarity": round(r["score"], 4), "Retrieved text": r["meta"]["text"][:700]}
        for i, r in enumerate(retrieved, start=1)
    ]

    # Weak retrieval: do not let the small model guess.
    if not retrieved or retrieved[0]["score"] < min_score:
        progress.clear()
        return NOT_FOUND, rows

    progress(0.45, "Loading the Amharic answer-generation model (first question only)...")
    tokenizer, model = get_generator()
    progress(0.60, "Generating an answer with the Amharic language model...")
    answer = generate_answer(tokenizer, model, construct_prompt(question, retrieved))

    # The model sometimes answers with a bare label (e.g. a sentiment word) instead of an answer.
    if answer.strip(" ።.") in LABEL_ONLY or len(answer.split()) < 3:
        progress(0.85, "Model returned a label instead of an answer; using the best matching passage...")
        answer = extractive_answer(embedder, question, retrieved)
    progress.clear()
    return answer, rows


# ============================================================
# STYLING
# ============================================================

st.markdown("""
<style>
.block-container { max-width: 1250px; padding-top: 2rem; }
#main-header { text-align:center; padding:34px 20px 26px; border-radius:18px;
  background:linear-gradient(135deg,#102b46,#176b87); color:white; margin-bottom:22px; }
#main-header h1 { font-size:32px; font-weight:750; margin:0 0 10px; color:white; padding:0; }
#main-header p { color:#e0f2fe; font-size:15px; margin:4px 0; }
div.stButton > button[kind="primary"] { background:linear-gradient(90deg,#087e8b,#145da0);
  border:none; color:white; font-weight:700; min-height:46px; border-radius:10px; }
div.stButton > button[kind="primary"]:hover { filter:brightness(1.1); }
#disclaimer { text-align:center; font-size:12px; color:#8995a3; padding:20px; }
footer { visibility:hidden; }
</style>
<div id="main-header">
  <h1>Amharic Legal Knowledge Assistant</h1>
  <p>Retrieval-Augmented Generation for Amharic legal documents</p>
  <p><b>Research Demonstration</b> &nbsp;|&nbsp; FAISS &nbsp;|&nbsp; Sentence Transformers &nbsp;|&nbsp; Llama 3.2 400M Amharic Instruct</p>
</div>
""", unsafe_allow_html=True)


# ============================================================
# USER INTERFACE
# ============================================================

ss = st.session_state
ss.setdefault("store", None)      # document index, private to this browser session
ss.setdefault("messages", [])
ss.setdefault("sources", [])

st.info("⚡ **Fast startup:** models load only when needed. The embedding model loads when you build the "
        "index; the Amharic generation model loads when you ask your first question. Downloaded models are cached.")

with st.sidebar:
    st.markdown("### 01 · Upload legal documents")
    pdfs = st.file_uploader("Legal PDF documents", type=["pdf"], accept_multiple_files=True)
    build_slot = st.container()
    if st.button("Build Document Index", type="primary", use_container_width=True):
        if not pdfs:
            st.error("እባክዎ ቢያንስ አንድ PDF ፋይል ይጫኑ።")
        else:
            try:
                ss.store = build_index(pdfs, build_slot)
                ss.messages, ss.sources = [], []
            except Exception as exc:
                ss.store = None
                st.error(f"Index creation failed: {exc}")
    if ss.store:
        st.success("Index built successfully.\n\n" + ss.store["summary"])
    else:
        st.caption("Upload one or more searchable PDF files, then build the index.")

    min_score = st.slider("Minimum similarity to answer", 0.0, 0.8, DEFAULT_MIN_SCORE, 0.05,
        help="If the best retrieved passage scores below this, the app says the answer was not found instead of guessing.")

    st.markdown("### 02 · About the system")
    st.markdown(
        "- **Embeddings:** multilingual MiniLM (loaded on index build)\n"
        "- **Retrieval:** FAISS cosine-similarity search\n"
        "- **Generation:** Llama-3.2-400M-Amharic-Instruct\n"
        "- **Top retrieved passages:** 3\n"
        "- **Chunking:** 200 words with approximately 40-word overlap"
    )

st.markdown("### 03 · Ask a legal question")
if not ss.messages:
    st.caption("Upload your legal PDFs and build the index to start asking questions.")
for m in ss.messages:
    with st.chat_message(m["role"]):
        st.markdown(m["content"])

if ss.messages and st.button("Clear conversation"):
    ss.messages, ss.sources = [], []
    st.rerun()

question = st.chat_input("ጥያቄዎን በአማርኛ ይጻፉ...", disabled=ss.store is None)
if question and question.strip():
    ss.messages.append({"role": "user", "content": question.strip()})
    with st.chat_message("user"):
        st.markdown(question.strip())
    with st.chat_message("assistant"):
        slot = st.container()
        try:
            answer, ss.sources = answer_question(question.strip(), ss.store, slot, min_score)
        except Exception as exc:
            answer, ss.sources = f"መልስ ማመንጨት አልተሳካም፦ {exc}", []
        st.markdown(answer)
    ss.messages.append({"role": "assistant", "content": answer})

with st.expander("Retrieved document sources", expanded=False):
    if ss.sources:
        st.caption("Evidence used to generate the latest answer")
        st.dataframe(ss.sources, hide_index=True, use_container_width=True)
    else:
        st.caption("Sources for the latest answer will appear here.")

with st.expander("About this research demonstration", expanded=False):
    st.markdown("""
**Pipeline:** PDF text extraction → text cleaning → sentence-aware chunking → multilingual sentence embeddings → FAISS retrieval → Amharic answer generation.

**Generation model:** `rasyosef/Llama-3.2-400M-Amharic-Instruct`.

**Embedding model:** `sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2`.

The index is built from the PDFs uploaded during the current session. Scanned PDFs containing only page images require OCR before they can be indexed.
""")

st.markdown("""
<div id="disclaimer"><b>Legal Disclaimer</b><br>
This application is an experimental research demonstration, not a substitute for advice from a qualified legal professional.
Answers are generated from uploaded documents and may be incomplete or incorrect. Always verify the cited source documents.</div>
""", unsafe_allow_html=True)
