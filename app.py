
import gc
import html
import re
import unicodedata

import numpy as np
import pymupdf
import streamlit as st
import torch

from transformers import (
    AutoTokenizer,
    AutoModelForCausalLM,
)

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


# ============================================================
# CONFIGURATION
# ============================================================

st.set_page_config(
    page_title="Amharic Legal Assistant",
    page_icon="⚖️",
    layout="wide",
    initial_sidebar_state="expanded",
)

MODEL_REPO = "rasyosef/Llama-3.2-400M-Amharic-Instruct"

N_THREADS = 2

MAX_NEW_TOKENS = 180
MODEL_CONTEXT = 1024
MAX_INPUT_TOKENS = MODEL_CONTEXT - MAX_NEW_TOKENS

CHUNK_WORDS = 170
CHUNK_OVERLAP = 30

TOP_K = 4
MAX_CONTEXT_TOKENS = 600


# ============================================================
# CUSTOM UI
# ============================================================

st.markdown(
    """
    <style>

    /* ------------------------------------------------
       GLOBAL
    ------------------------------------------------ */

    .stApp {
        background: #f7f8fa;
        color: #1e293b;
    }

    .block-container {
        max-width: 1200px;
        padding-top: 2rem;
        padding-bottom: 3rem;
    }

    html, body, [class*="css"] {
        font-family: Inter, -apple-system, BlinkMacSystemFont,
                     "Segoe UI", sans-serif;
    }

    /* ------------------------------------------------
       HEADINGS
    ------------------------------------------------ */

    h1, h2, h3 {
        color: #172b4d !important;
        font-weight: 650 !important;
        letter-spacing: -0.4px;
    }

    p, label, li {
        color: #475569;
    }

    /* ------------------------------------------------
       HEADER
    ------------------------------------------------ */

    .app-header {
        padding: 8px 0 22px 0;
    }

    .app-title {
        font-size: 29px;
        font-weight: 750;
        letter-spacing: -0.8px;
        color: #17345c;
        margin-bottom: 5px;
    }

    .app-subtitle {
        font-size: 14px;
        color: #64748b;
        line-height: 1.6;
    }

    .header-line {
        height: 1px;
        background: #e2e8f0;
        margin-top: 18px;
        margin-bottom: 24px;
    }

    /* ------------------------------------------------
       SIDEBAR
    ------------------------------------------------ */

    section[data-testid="stSidebar"] {
        background: #f0f3f8;
        border-right: 1px solid #e2e8f0;
    }

    section[data-testid="stSidebar"] h1,
    section[data-testid="stSidebar"] h2,
    section[data-testid="stSidebar"] h3,
    section[data-testid="stSidebar"] p,
    section[data-testid="stSidebar"] span,
    section[data-testid="stSidebar"] label {
        color: #253b59 !important;
    }

    section[data-testid="stSidebar"] .stButton button {
        width: 100%;
    }

    /* ------------------------------------------------
       BUTTONS
    ------------------------------------------------ */

    .stButton > button {
        background: #245da8;
        color: white !important;
        border: 1px solid #245da8;
        border-radius: 8px;
        font-weight: 600;
        min-height: 42px;
        transition: all 0.2s ease;
    }

    .stButton > button p {
        color: white !important;
    }

    .stButton > button:hover {
        background: #19477f;
        border-color: #19477f;
        color: white !important;
    }

    /* ------------------------------------------------
       INPUTS
    ------------------------------------------------ */

    .stTextArea textarea {
        background: white !important;
        border: 1px solid #d5deea !important;
        border-radius: 9px !important;
        color: #172b4d !important;
        font-size: 15px !important;
        line-height: 1.7 !important;
        padding: 13px !important;
    }

    .stTextArea textarea:focus {
        border-color: #3978c7 !important;
        box-shadow: 0 0 0 1px #3978c7 !important;
    }

    .stTextArea textarea::placeholder {
        color: #94a3b8 !important;
    }

    /* ------------------------------------------------
       ANSWER CARD
    ------------------------------------------------ */

    .answer-card {
        background: white;
        border: 1px solid #e2e8f0;
        border-radius: 12px;
        padding: 25px 28px;
        margin-top: 12px;
        margin-bottom: 18px;
        box-shadow: 0 2px 8px rgba(15, 23, 42, 0.035);
    }

    .answer-label {
        font-size: 12px;
        text-transform: uppercase;
        letter-spacing: 1px;
        font-weight: 700;
        color: #3978c7;
        margin-bottom: 12px;
    }

    .answer-content {
        color: #24364b;
        font-size: 15px;
        line-height: 1.95;
        overflow-wrap: anywhere;
        white-space: pre-wrap;
    }

    /* ------------------------------------------------
       DOCUMENT CARDS
    ------------------------------------------------ */

    .document-card {
        background: white;
        border: 1px solid #e2e8f0;
        border-radius: 9px;
        padding: 13px 15px;
        margin-bottom: 9px;
    }

    .document-name {
        font-weight: 650;
        color: #243b5a;
        font-size: 13px;
        overflow-wrap: anywhere;
    }

    .document-meta {
        color: #8290a4;
        font-size: 12px;
        margin-top: 5px;
    }

    /* ------------------------------------------------
       METRICS
    ------------------------------------------------ */

    div[data-testid="stMetric"] {
        background: white;
        padding: 15px;
        border: 1px solid #e2e8f0;
        border-radius: 10px;
    }

    div[data-testid="stMetricLabel"] {
        color: #64748b !important;
    }

    div[data-testid="stMetricValue"] {
        color: #1e3a5f !important;
    }

    /* ------------------------------------------------
       EXPANDERS
    ------------------------------------------------ */

    div[data-testid="stExpander"] {
        background: white;
        border: 1px solid #e2e8f0;
        border-radius: 9px;
        margin-bottom: 8px;
    }

    div[data-testid="stExpander"] summary {
        color: #263d5b !important;
    }

    /* ------------------------------------------------
       FILE UPLOADER
    ------------------------------------------------ */

    div[data-testid="stFileUploader"] {
        background: white;
        border: 1px dashed #cbd5e1;
        border-radius: 9px;
        padding: 8px;
    }

    /* ------------------------------------------------
       ALERTS
    ------------------------------------------------ */

    div[data-testid="stAlert"] {
        border-radius: 9px;
    }

    /* ------------------------------------------------
       FOOTER
    ------------------------------------------------ */

    .app-footer {
        border-top: 1px solid #e2e8f0;
        margin-top: 40px;
        padding-top: 17px;
        color: #94a3b8;
        font-size: 12px;
        text-align: center;
    }

    </style>
    """,
    unsafe_allow_html=True,
)


# ============================================================
# MODEL LOADING
# ============================================================

@st.cache_resource(show_spinner="Loading Amharic language model...")

def get_model():

    torch.set_num_threads(N_THREADS)

    tokenizer = AutoTokenizer.from_pretrained(
        MODEL_REPO,
        use_fast=True,
    )

    model = AutoModelForCausalLM.from_pretrained(
        MODEL_REPO,
        torch_dtype=torch.float32,
        low_cpu_mem_usage=True,
    )

    model.to("cpu")
    model.eval()

    return model, tokenizer


# ============================================================
# TEXT NORMALIZATION
# ============================================================

def normalize_text(text):

    if not text:
        return ""

    text = unicodedata.normalize("NFC", str(text))
    text = text.replace("\x00", " ")
    text = re.sub(r"\s+", " ", text)

    return text.strip()


# ============================================================
# PDF EXTRACTION
# ============================================================

def extract_pdf_text(pdf_bytes):

    document = pymupdf.open(
        stream=pdf_bytes,
        filetype="pdf",
    )

    pages = []

    for page_number, page in enumerate(document):

        text = normalize_text(
            page.get_text("text")
        )

        if text:
            pages.append({
                "page": page_number + 1,
                "text": text,
            })

    document.close()

    return pages


# ============================================================
# DOCUMENT CHUNKING
# ============================================================

def create_chunks(pages, filename):

    chunks = []

    for page in pages:

        words = page["text"].split()

        if not words:
            continue

        start = 0

        while start < len(words):

            end = start + CHUNK_WORDS

            chunk_text = " ".join(
                words[start:end]
            )

            if len(chunk_text.strip()) > 20:

                chunks.append({
                    "text": chunk_text,
                    "filename": filename,
                    "page": page["page"],
                })

            if end >= len(words):
                break

            start = end - CHUNK_OVERLAP

    return chunks


# ============================================================
# TF-IDF SEARCH INDEX
# ============================================================

def build_index(chunks):

    if not chunks:
        return None, None

    texts = [
        chunk["text"]
        for chunk in chunks
    ]

    vectorizer = TfidfVectorizer(
        analyzer="char_wb",
        ngram_range=(2, 5),
        min_df=1,
        sublinear_tf=True,
        max_features=150000,
    )

    matrix = vectorizer.fit_transform(texts)

    return vectorizer, matrix


# ============================================================
# DOCUMENT RETRIEVAL
# ============================================================

def retrieve_documents(
    question,
    chunks,
    vectorizer,
    matrix,
    top_k=TOP_K,
):

    if not chunks or vectorizer is None:
        return []

    question_vector = vectorizer.transform(
        [normalize_text(question)]
    )

    scores = cosine_similarity(
        question_vector,
        matrix,
    ).flatten()

    top_indices = np.argsort(scores)[::-1][:top_k]

    results = []

    for index in top_indices:

        if scores[index] <= 0:
            continue

        result = chunks[index].copy()
        result["score"] = float(scores[index])

        results.append(result)

    return results


# ============================================================
# BUILD TOKEN-LIMITED CONTEXT
# ============================================================

def build_context(results, tokenizer):

    context_parts = []
    used_tokens = 0

    for result in results:

        source = (
            f"[Source: {result['filename']}, "
            f"Page: {result['page']}]\n"
        )

        content = source + result["text"]

        tokens = tokenizer.encode(
            content,
            add_special_tokens=False,
        )

        remaining = MAX_CONTEXT_TOKENS - used_tokens

        if remaining <= 0:
            break

        tokens = tokens[:remaining]

        if not tokens:
            continue

        context_parts.append(
            tokenizer.decode(
                tokens,
                skip_special_tokens=True,
            )
        )

        used_tokens += len(tokens)

    return "\n\n".join(context_parts)


# ============================================================
# IMPROVED LEGAL ANSWERING PROMPT
# ============================================================

def build_messages(question, context):

    system_message = """
You are a professional Amharic and English legal document
assistant specializing in Ethiopian legal documents.

Your responsibility is to provide accurate, clear, and
well-organized answers based strictly on the supplied
document excerpts.

LANGUAGE:
- Answer in the same language as the user's question.
- Use natural, grammatically correct Amharic or English.
- Avoid unnecessary technical language.
- Explain difficult legal terminology in simple language.

ACCURACY:
- Use only information supported by the supplied excerpts.
- Never invent legal provisions, article numbers, dates,
  institutions, or legal requirements.
- Never assume that missing information exists.
- If the documents do not provide sufficient information,
  clearly acknowledge this limitation.
- Distinguish documented facts from your explanations.

ANSWER STRUCTURE:
- Start with a direct answer to the question.
- Use short paragraphs and logical organization.
- Use headings only when they improve readability.
- Use numbered lists for procedures or sequential steps.
- Use bullet points for multiple requirements or conditions.
- Explain relevant legal provisions in understandable terms.
- Avoid repeating the same information.
- Do not produce unnecessary introductions or conclusions.

SOURCE REFERENCES:
- Reference the supplied document and page when possible.
- Use the source labels exactly as provided.
- Do not invent citations.

OUTPUT QUALITY:
- Write in a professional, neutral, informative tone.
- Avoid conversational filler.
- Avoid excessive repetition.
- Keep the answer concise but sufficiently detailed.
- Do not include unsupported legal advice.
"""

    user_message = f"""
DOCUMENT EXCERPTS:

{context}

USER QUESTION:

{question}

Write a clear, professionally structured answer using
the instructions above.
"""

    return [
        {
            "role": "system",
            "content": system_message.strip(),
        },
        {
            "role": "user",
            "content": user_message.strip(),
        },
    ]


# ============================================================
# GENERATE ANSWER
# ============================================================

@torch.inference_mode()

def generate_answer(
    question,
    context,
    model,
    tokenizer,
):

    messages = build_messages(
        question,
        context,
    )

    inputs = tokenizer.apply_chat_template(
        messages,
        add_generation_prompt=True,
        tokenize=True,
        return_dict=True,
        return_tensors="pt",
    )

    input_ids = inputs["input_ids"]
    attention_mask = inputs.get("attention_mask")

    if input_ids.shape[1] > MAX_INPUT_TOKENS:

        input_ids = input_ids[:, -MAX_INPUT_TOKENS:]

        if attention_mask is not None:
            attention_mask = attention_mask[
                :, -MAX_INPUT_TOKENS:
            ]

    generation_inputs = {
        "input_ids": input_ids,
    }

    if attention_mask is not None:
        generation_inputs["attention_mask"] = attention_mask

    output = model.generate(
        **generation_inputs,

        max_new_tokens=MAX_NEW_TOKENS,

        do_sample=False,

        repetition_penalty=1.1,

        no_repeat_ngram_size=3,

        eos_token_id=tokenizer.eos_token_id,

        pad_token_id=(
            tokenizer.pad_token_id
            if tokenizer.pad_token_id is not None
            else tokenizer.eos_token_id
        ),

        use_cache=True,
    )

    generated_ids = output[
        0, input_ids.shape[1]:
    ]

    answer = tokenizer.decode(
        generated_ids,
        skip_special_tokens=True,
    )

    return normalize_text(answer)


# ============================================================
# SESSION STATE
# ============================================================

DEFAULT_STATE = {
    "chunks": [],
    "vectorizer": None,
    "matrix": None,
    "documents": [],
    "history": [],
}

for key, value in DEFAULT_STATE.items():

    if key not in st.session_state:
        st.session_state[key] = value


# ============================================================
# APPLICATION HEADER
# ============================================================

st.markdown(
    """
    <div class="app-header">

        <div class="app-title">
            ⚖️ Amharic Legal Document Assistant
        </div>

        <div class="app-subtitle">
            Search, understand, and ask questions about
            Ethiopian legal documents in Amharic or English.
        </div>

    </div>

    <div class="header-line"></div>
    """,
    unsafe_allow_html=True,
)


# ============================================================
# SIDEBAR: DOCUMENT MANAGEMENT
# ============================================================

with st.sidebar:

    st.markdown("## Document Library")

    st.caption(
        "Upload and process your legal PDF documents."
    )

    uploaded_files = st.file_uploader(
        "Upload PDF files",
        type=["pdf"],
        accept_multiple_files=True,
    )

    process_documents = st.button(
        "Process Documents",
        use_container_width=True,
        type="primary",
    )

    if process_documents:

        if not uploaded_files:

            st.warning(
                "Upload at least one PDF document."
            )

        else:

            all_chunks = []
            processed_documents = []

            progress = st.progress(0)
            status = st.empty()

            for i, uploaded_file in enumerate(uploaded_files):

                try:

                    status.write(
                        f"Reading {uploaded_file.name}..."
                    )

                    pages = extract_pdf_text(
                        uploaded_file.getvalue()
                    )

                    chunks = create_chunks(
                        pages,
                        uploaded_file.name,
                    )

                    all_chunks.extend(chunks)

                    processed_documents.append({
                        "filename": uploaded_file.name,
                        "pages": len(pages),
                        "chunks": len(chunks),
                    })

                except Exception as e:

                    st.error(
                        f"Could not process "
                        f"{uploaded_file.name}: {e}"
                    )

                progress.progress(
                    (i + 1) / len(uploaded_files)
                )

            if all_chunks:

                status.write(
                    "Building document search index..."
                )

                vectorizer, matrix = build_index(
                    all_chunks
                )

                st.session_state.chunks = all_chunks
                st.session_state.vectorizer = vectorizer
                st.session_state.matrix = matrix
                st.session_state.documents = processed_documents
                st.session_state.history = []

                status.success(
                    "Document library is ready."
                )

            else:

                status.error(
                    "No readable text was found in the PDFs."
                )

    st.divider()

    st.markdown("### Loaded Documents")

    if st.session_state.documents:

        for document in st.session_state.documents:

            st.markdown(
                f"""
                <div class="document-card">

                    <div class="document-name">
                        📄 {html.escape(document['filename'])}
                    </div>

                    <div class="document-meta">
                        {document['pages']} pages
                        · {document['chunks']} chunks
                    </div>

                </div>
                """,
                unsafe_allow_html=True,
            )

        st.caption(
            f"{len(st.session_state.documents)} documents "
            f"· {len(st.session_state.chunks)} total chunks"
        )

    else:

        st.caption("No documents have been loaded.")

    st.divider()

    if st.button(
        "Clear Document Library",
        use_container_width=True,
    ):

        st.session_state.chunks = []
        st.session_state.vectorizer = None
        st.session_state.matrix = None
        st.session_state.documents = []
        st.session_state.history = []

        st.rerun()

    st.markdown("---")

    st.caption("Language model")

    st.caption("Llama 3.2 · 400M · Amharic Instruct")


# ============================================================
# MAIN APPLICATION
# ============================================================

if not st.session_state.chunks:

    st.markdown("### Document Question Answering")

    st.write(
        "Your document library is currently empty. "
        "Upload your Ethiopian legal PDFs using the sidebar "
        "to start asking questions."
    )

    st.info(
        "Supported languages: Amharic and English."
    )

else:

    # --------------------------------------------------------
    # LIBRARY OVERVIEW
    # --------------------------------------------------------

    st.markdown("### Document Overview")

    col1, col2, col3 = st.columns(3)

    with col1:
        st.metric(
            "Documents",
            len(st.session_state.documents),
        )

    with col2:
        st.metric(
            "Indexed passages",
            len(st.session_state.chunks),
        )

    with col3:
        st.metric(
            "Supported languages",
            "2",
        )

    st.divider()

    # --------------------------------------------------------
    # QUESTION INTERFACE
    # --------------------------------------------------------

    st.markdown("### Ask a Legal Question")

    st.caption(
        "Ask a question about the uploaded documents. "
        "You can write in Amharic or English."
    )

    with st.form("question_form"):

        question = st.text_area(
            "Your question",
            placeholder=(
                "የሥራ ውል ሕጋዊ መስፈርቶች ምንድናቸው?\n\n"
                "Or ask in English..."
            ),
            height=115,
            label_visibility="collapsed",
        )

        ask_button = st.form_submit_button(
            "Generate Answer",
            use_container_width=True,
            type="primary",
        )

    # --------------------------------------------------------
    # QUESTION PROCESSING
    # --------------------------------------------------------

    if ask_button:

        if not question.strip():

            st.warning(
                "Enter a question before generating an answer."
            )

        else:

            try:

                with st.spinner(
                    "Searching the uploaded legal documents..."
                ):

                    results = retrieve_documents(
                        question,
                        st.session_state.chunks,
                        st.session_state.vectorizer,
                        st.session_state.matrix,
                    )

                if not results:

                    st.warning(
                        "No relevant passages were found. "
                        "Try rephrasing your question."
                    )

                else:

                    model, tokenizer = get_model()

                    context = build_context(
                        results,
                        tokenizer,
                    )

                    with st.spinner(
                        "Preparing your answer..."
                    ):

                        answer = generate_answer(
                            question,
                            context,
                            model,
                            tokenizer,
                        )

                    if not answer:

                        st.warning(
                            "The model returned an empty answer. "
                            "Try rephrasing your question."
                        )

                    else:

                        st.session_state.history.append({
                            "question": question,
                            "answer": answer,
                            "sources": results,
                        })

            except Exception as e:

                st.error(
                    f"An error occurred: {str(e)}"
                )

    # --------------------------------------------------------
    # DISPLAY LATEST ANSWER
    # --------------------------------------------------------

    if st.session_state.history:

        latest = st.session_state.history[-1]

        st.divider()

        st.markdown("### Answer")

        st.markdown(
            """
            <div class="answer-card">
                <div class="answer-label">
                    Legal document response
                </div>
            """,
            unsafe_allow_html=True,
        )

        st.markdown(
            latest["answer"]
        )

        st.markdown(
            "</div>",
            unsafe_allow_html=True,
        )

        st.caption(
            "AI-generated response. Verify important legal "
            "interpretations against the original legislation."
        )

        # ----------------------------------------------------
        # RETRIEVED SOURCES
        # ----------------------------------------------------

        st.markdown("### Retrieved Sources")

        st.caption(
            "The following passages were retrieved "
            "to generate this answer."
        )

        for i, result in enumerate(
            latest["sources"], 1
        ):

            with st.expander(
                f"{i}. {result['filename']} "
                f"· Page {result['page']} "
                f"· Relevance {result['score']:.3f}"
            ):

                st.write(result["text"])

        # ----------------------------------------------------
        # DOWNLOAD ANSWER
        # ----------------------------------------------------

        answer_text = (
            f"Question:\n{latest['question']}\n\n"
            f"Answer:\n{latest['answer']}\n\n"
            f"Sources:\n"
        )

        for source in latest["sources"]:

            answer_text += (
                f"- {source['filename']}, "
                f"Page {source['page']}\n"
            )

        st.download_button(
            "Download Answer",
            data=answer_text,
            file_name="legal_answer.txt",
            mime="text/plain",
        )

    # --------------------------------------------------------
    # QUESTION HISTORY
    # --------------------------------------------------------

    if len(st.session_state.history) > 1:

        st.divider()

        st.markdown("### Previous Questions")

        for item in reversed(
            st.session_state.history[:-1]
        ):

            with st.expander(
                item["question"]
            ):

                st.markdown(item["answer"])

                st.markdown("**Sources**")

                for source in item["sources"]:

                    st.caption(
                        f"{source['filename']} "
                        f"· Page {source['page']}"
                    )


# ============================================================
# FOOTER
# ============================================================

st.markdown(
    """
    <div class="app-footer">
        Amharic Legal Document Assistant
        · Document-grounded question answering
    </div>
    """,
    unsafe_allow_html=True,
)
