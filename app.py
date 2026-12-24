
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
    page_title="Amharic Legal Document Assistant",
    page_icon="⚖️",
    layout="wide",
)

MODEL_REPO = "rasyosef/Llama-3.2-1B-Amharic-Instruct"

N_THREADS = 2

MAX_NEW_TOKENS = 256

# Llama 3.2 supports a much larger context window.
MODEL_CONTEXT = 8192

MAX_INPUT_TOKENS = MODEL_CONTEXT - MAX_NEW_TOKENS

CHUNK_WORDS = 170
CHUNK_OVERLAP = 30

TOP_K = 4

MAX_CONTEXT_TOKENS = 5000


# ============================================================
# PAGE STYLING
# ============================================================

st.markdown(
    """
    <style>

    .stApp {
        background-color: #f5f7fb !important;
        color: #172b4d !important;
    }

    .block-container {
        max-width: 1100px;
        padding-top: 1.8rem;
        padding-bottom: 3rem;
    }

    /* Main text */
    .stApp p,
    .stApp label,
    .stApp h1,
    .stApp h2,
    .stApp h3,
    .stApp h4,
    .stApp li {
        color: #172b4d !important;
    }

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

    /* Sidebar */
    section[data-testid="stSidebar"] {
        background-color: #edf1f7 !important;
    }

    section[data-testid="stSidebar"] p,
    section[data-testid="stSidebar"] span,
    section[data-testid="stSidebar"] label,
    section[data-testid="stSidebar"] h1,
    section[data-testid="stSidebar"] h2,
    section[data-testid="stSidebar"] h3 {
        color: #172b4d !important;
    }

    /* Text area */
    .stTextArea textarea {
        background-color: #ffffff !important;
        color: #172b4d !important;
        border: 1px solid #cbd5e1 !important;
        border-radius: 8px !important;
    }

    .stTextArea textarea::placeholder {
        color: #8995a5 !important;
    }

    /* Buttons */
    .stButton > button {
        background-color: #245da8 !important;
        color: #ffffff !important;
        border: none !important;
        border-radius: 8px !important;
        font-weight: 600;
    }

    .stButton > button p,
    .stButton > button span {
        color: #ffffff !important;
    }

    .stButton > button:hover {
        background-color: #19477f !important;
    }

    /* Answer */
    .answer-box {
        background-color: #eaf2ff !important;
        color: #172b4d !important;
        border: 1px solid #c5d7f0 !important;
        border-left: 5px solid #2864b4 !important;
        border-radius: 10px;
        padding: 20px 22px;
        line-height: 1.9;
        font-size: 1.05rem;
        overflow-wrap: anywhere;
        white-space: pre-wrap;
    }

    .answer-box,
    .answer-box * {
        color: #172b4d !important;
    }

    /* Expanders */
    div[data-testid="stExpander"] {
        background-color: #ffffff !important;
        border: 1px solid #dce3ec !important;
        border-radius: 8px;
    }

    div[data-testid="stExpander"] p,
    div[data-testid="stExpander"] span {
        color: #172b4d !important;
    }

    /* File uploader */
    div[data-testid="stFileUploader"] {
        background-color: #ffffff !important;
        border-radius: 8px;
    }

    div[data-testid="stFileUploader"] * {
        color: #172b4d !important;
    }

    /* Alerts */
    div[data-testid="stAlert"] p {
        color: #172b4d !important;
    }

    hr {
        border-color: #dce3ec !important;
    }

    </style>
    """,
    unsafe_allow_html=True,
)


# ============================================================
# MODEL LOADING
# ============================================================

@st.cache_resource(show_spinner="Downloading Llama-3.2-1B-Amharic...")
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
# BUILD SEARCH INDEX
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
# RETRIEVAL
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
            f"[Document: {result['filename']}, "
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

        if len(tokens) > remaining:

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
# BUILD CHAT PROMPT
# ============================================================

def build_messages(question, context):

    system_message = """
You are an Amharic and English legal document assistant.

Your task is to answer questions using the supplied legal documents.

Instructions:

1. Answer in the same language as the user's question.
2. Use clear, natural, understandable language.
3. Base your answer on the provided legal documents.
4. Do not invent legal articles, provisions, dates, or facts.
5. If the documents do not contain the answer, explicitly say so.
6. Explain relevant legal provisions in simple language.
7. Distinguish between what the document explicitly states and your explanation.
8. Be concise but provide enough detail to answer the question.
9. When possible, identify the relevant article or section.
"""

    user_message = f"""
LEGAL DOCUMENT EXCERPTS:

{context}

QUESTION:

{question}

Provide an accurate answer based on the excerpts above.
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

    # Keep the most recent portion of the prompt if necessary.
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

        do_sample=True,

        temperature=0.3,

        top_k=8,

        top_p=0.8,

        repetition_penalty=1.05,

        eos_token_id=tokenizer.eos_token_id,

        pad_token_id=tokenizer.pad_token_id
        if tokenizer.pad_token_id is not None
        else tokenizer.eos_token_id,

        use_cache=True,
    )

    generated_ids = output[
        0, input_ids.shape[1]:
    ]

    answer = tokenizer.decode(
        generated_ids,
        skip_special_tokens=True,
    )

    answer = normalize_text(answer)

    return answer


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
    '<div class="main-title">'
    '⚖️ Amharic Legal Document Assistant'
    '</div>',
    unsafe_allow_html=True,
)

st.markdown(
    '<div class="subtitle">'
    'Upload Ethiopian legal documents and ask questions '
    'in Amharic or English.'
    '</div>',
    unsafe_allow_html=True,
)

st.divider()


# ============================================================
# SIDEBAR: DOCUMENT MANAGEMENT
# ============================================================

with st.sidebar:

    st.header("Legal Documents")

    uploaded_files = st.file_uploader(
        "Upload PDF documents",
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
                        f"Processing {uploaded_file.name}..."
                    )

                    pdf_bytes = uploaded_file.getvalue()

                    pages = extract_pdf_text(pdf_bytes)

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
                        f"Error processing "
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
                    "Documents processed successfully!"
                )

            else:

                status.error(
                    "No readable text found in the PDFs."
                )

    st.divider()

    st.subheader("Loaded Documents")

    if st.session_state.documents:

        for document in st.session_state.documents:

            st.write(
                f"📄 **{document['filename']}**"
            )

            st.caption(
                f"{document['pages']} pages · "
                f"{document['chunks']} chunks"
            )

        st.info(
            f"Total chunks: {len(st.session_state.chunks)}"
        )

    else:

        st.caption("No documents loaded yet.")

    if st.button(
        "Clear Documents",
        use_container_width=True,
    ):

        st.session_state.chunks = []

        st.session_state.vectorizer = None

        st.session_state.matrix = None

        st.session_state.documents = []

        st.session_state.history = []

        st.rerun()


# ============================================================
# MAIN QUESTION-ANSWERING INTERFACE
# ============================================================

if not st.session_state.chunks:

    st.info(
        "Upload and process your legal PDF documents "
        "using the sidebar to get started."
    )

else:

    st.subheader("Ask a Legal Question")

    question = st.text_area(
        "Enter your question in Amharic or English:",
        placeholder="የሥራ ውል ሕጋዊ መስፈርቶች ምንድናቸው?",
        height=110,
    )

    ask_button = st.button(
        "Generate Answer",
        type="primary",
        use_container_width=True,
    )

    if ask_button:

        if not question.strip():

            st.warning(
                "Enter a question first."
            )

        else:

            try:

                with st.spinner(
                    "Searching legal documents..."
                ):

                    results = retrieve_documents(
                        question,
                        st.session_state.chunks,
                        st.session_state.vectorizer,
                        st.session_state.matrix,
                    )

                if not results:

                    st.warning(
                        "No relevant passages were found "
                        "in the uploaded documents."
                    )

                else:

                    model, tokenizer = get_model()

                    context = build_context(
                        results,
                        tokenizer,
                    )

                    with st.spinner(
                        "Generating answer with Llama-3.2-1B-Amharic..."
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

                        st.markdown("### Answer")

                        st.markdown(
                            '<div class="answer-box">'
                            + html.escape(answer)
                            + '</div>',
                            unsafe_allow_html=True,
                        )

                        st.markdown("### Retrieved Sources")

                        for i, result in enumerate(results, 1):

                            with st.expander(
                                f"{i}. {result['filename']} "
                                f"— Page {result['page']} "
                                f"(Score: {result['score']:.3f})"
                            ):

                                st.write(result["text"])

                        st.session_state.history.append({
                            "question": question,
                            "answer": answer,
                            "sources": results,
                        })

                        st.caption(
                            "AI-generated answers may contain errors. "
                            "Verify legal interpretations against "
                            "the original legislation."
                        )

            except Exception as e:

                st.error(
                    f"An error occurred: {str(e)}"
                )


# ============================================================
# QUESTION HISTORY
# ============================================================

if st.session_state.history:

    st.divider()

    st.subheader("Previous Questions")

    for item in reversed(
        st.session_state.history[:-1]
    ):

        with st.expander(
            item["question"]
        ):

            st.write(item["answer"])

            st.markdown("**Sources**")

            for source in item["sources"]:

                st.caption(
                    f"{source['filename']} — "
                    f"Page {source['page']}"
                )
