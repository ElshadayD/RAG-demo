
import gc
import hashlib
import re
import unicodedata
from pathlib import Path

import numpy as np
import pymupdf
import sentencepiece as spm
import streamlit as st
import torch

from huggingface_hub import hf_hub_download
from transformers import LlamaForCausalLM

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

MODEL_REPO = "fidelizML/AmhariXLM-120M-v3"

N_THREADS = 2
MAX_NEW_TOKENS = 180

CHUNK_WORDS = 170
CHUNK_OVERLAP = 30
TOP_K = 4

# AmhariXLM has a 1024-token context window.
MAX_CONTEXT_TOKENS = 650
MAX_PROMPT_TOKENS = 1023

NUMBER_RE = re.compile(r"(?<!\d)\d+")
NUMERIC_TOKEN_RE = re.compile(r"<N(\d{1,2})>")


# ============================================================
# PAGE STYLING
# ============================================================

st.markdown(
    """
    <style>
    .stApp {
        background-color: #fbfcfe;
    }

    .block-container {
        max-width: 1100px;
        padding-top: 1.8rem;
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

    .answer-box, .answer-box p, .answer-box span {
        color: #172b4d !important;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


# ============================================================
# NUMERIC PREPROCESSING
# Required by AmhariXLM-120M-v3
# ============================================================

def split_number(number):
    first_length = len(number) % 2 or 2

    parts = (
        [number[:first_length]]
        + [
            number[i:i + 2]
            for i in range(first_length, len(number), 2)
        ]
    )

    return "".join(f"<N{p}>" for p in parts)


def prepare_text(text):
    if text is None:
        text = ""

    text = str(text)

    return NUMBER_RE.sub(
        lambda match: split_number(match.group(0)),
        text,
    )


def restore_numeric_tokens(text):
    return NUMERIC_TOKEN_RE.sub(
        lambda match: match.group(1),
        text,
    )


def normalize_output(text):
    return (
        text.replace("</thought>", "</think>")
        .replace("<thought>", "<think>")
    )


# ============================================================
# MODEL DOWNLOAD AND LOADING
# ============================================================

@st.cache_resource(show_spinner="Downloading AmhariXLM model...")
def download_model_files():

    tokenizer_path = hf_hub_download(
        repo_id=MODEL_REPO,
        filename="tokenizer.model",
    )

    return tokenizer_path


@st.cache_resource(show_spinner="Loading AmhariXLM-120M-v3...")
def get_model():

    tokenizer_path = download_model_files()

    # Native SentencePiece tokenizer.
    sp = spm.SentencePieceProcessor(
        model_file=tokenizer_path
    )

    # CPU inference.
    device = torch.device("cpu")

    torch.set_num_threads(N_THREADS)

    model = LlamaForCausalLM.from_pretrained(
        MODEL_REPO,
        torch_dtype=torch.float32,
        low_cpu_mem_usage=True,
    )

    model.to(device)
    model.eval()

    return model, sp, device


# ============================================================
# TEXT NORMALIZATION
# ============================================================

def normalize_text(text):

    if not text:
        return ""

    text = unicodedata.normalize("NFC", text)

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

        text = page.get_text("text")

        text = normalize_text(text)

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

            chunk_text = " ".join(words[start:end])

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
# DOCUMENT INDEX
# ============================================================

def build_index(chunks):

    if not chunks:
        return None, None

    texts = [
        chunk["text"]
        for chunk in chunks
    ]

    # Character n-grams work better than word-only
    # matching for Amharic and other morphologically
    # rich languages.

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

    question = normalize_text(question)

    question_vector = vectorizer.transform(
        [question]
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
# TOKEN-AWARE CONTEXT CONSTRUCTION
# ============================================================

def build_context(results, sp):

    context_parts = []

    used_tokens = 0

    for i, result in enumerate(results):

        source = (
            f"[Document: {result['filename']}, "
            f"Page: {result['page']}]\n"
        )

        content = source + result["text"]

        tokens = sp.encode(
            prepare_text(content),
            out_type=int,
        )

        remaining = MAX_CONTEXT_TOKENS - used_tokens

        if remaining <= 0:
            break

        if len(tokens) > remaining:

            tokens = tokens[:remaining]

            content = sp.decode(tokens)

        context_parts.append(content)

        used_tokens += len(tokens)

    return "\n\n".join(context_parts)


# ============================================================
# MODEL INFERENCE
# ============================================================

@torch.inference_mode()
def generate_answer(
    question,
    context,
    model,
    sp,
    device,
):

    # Keep the question near the beginning.
    # AmhariXLM was trained using completion-style prompts,
    # not ChatML or conversational templates.

    prompt = (
        f"Question: {question}\n\n"
        f"Relevant legal document excerpts:\n"
        f"{context}\n\n"
        f"Answer the question using the provided "
        f"legal documents. Give a clear answer in "
        f"the language of the question. Do not invent "
        f"legal provisions or information not supported "
        f"by the documents.\n"
        f"Answer:\n"
    )

    prepared_prompt = prepare_text(prompt)

    prompt_ids = sp.encode(
        prepared_prompt,
        out_type=int,
    )

    # Respect the model's 1024-token context window.
    max_input_tokens = max(
        1,
        MAX_PROMPT_TOKENS - MAX_NEW_TOKENS,
    )

    prompt_ids = prompt_ids[:max_input_tokens]

    input_ids = torch.tensor(
        [prompt_ids],
        dtype=torch.long,
        device=device,
    )

    output = model.generate(
        input_ids,

        max_new_tokens=MAX_NEW_TOKENS,

        do_sample=False,

        pad_token_id=model.config.pad_token_id,

        eos_token_id=model.config.eos_token_id,

        repetition_penalty=1.05,

        use_cache=True,
    )

    generated_ids = output[0, len(prompt_ids):].tolist()

    answer = sp.decode(generated_ids)

    answer = restore_numeric_tokens(answer)

    answer = normalize_output(answer)

    answer = answer.strip()

    # Hide internal reasoning blocks if present.
    if "</think>" in answer:
        answer = answer.split("</think>")[-1].strip()

    answer = re.sub(
        r"<think>.*?</think>",
        "",
        answer,
        flags=re.DOTALL,
    ).strip()

    return answer


# ============================================================
# SESSION STATE
# ============================================================

if "chunks" not in st.session_state:
    st.session_state.chunks = []

if "vectorizer" not in st.session_state:
    st.session_state.vectorizer = None

if "matrix" not in st.session_state:
    st.session_state.matrix = None

if "documents" not in st.session_state:
    st.session_state.documents = []

if "history" not in st.session_state:
    st.session_state.history = []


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
# SIDEBAR: DOCUMENT UPLOAD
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

            st.warning("Upload at least one PDF document.")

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
                        f"Could not process "
                        f"{uploaded_file.name}: {e}"
                    )

                progress.progress(
                    (i + 1) / len(uploaded_files)
                )

            if all_chunks:

                status.write("Building document search index...")

                vectorizer, matrix = build_index(all_chunks)

                st.session_state.chunks = all_chunks

                st.session_state.vectorizer = vectorizer

                st.session_state.matrix = matrix

                st.session_state.documents = processed_documents

                st.session_state.history = []

                status.success("Documents processed successfully!")

            else:

                status.error(
                    "No readable text was found in the uploaded PDFs."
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
        placeholder=(
            "ስለ የሥራ ውል ሕጋዊ መስፈርቶች "
            "ምን ይላል?"
        ),
        height=110,
    )

    ask_button = st.button(
        "Generate Answer",
        type="primary",
        use_container_width=True,
    )

    if ask_button:

        if not question.strip():

            st.warning("Enter a question first.")

        else:

            try:

                # Retrieve relevant legal passages.
                with st.spinner("Searching legal documents..."):

                    results = retrieve_documents(
                        question,
                        st.session_state.chunks,
                        st.session_state.vectorizer,
                        st.session_state.matrix,
                        top_k=TOP_K,
                    )

                if not results:

                    st.warning(
                        "No sufficiently relevant passages "
                        "were found in the uploaded documents."
                    )

                else:

                    # Build context using the native tokenizer.
                    model, sp, device = get_model()

                    context = build_context(
                        results,
                        sp,
                    )

                    # Generate grounded answer.
                    with st.spinner(
                        "Generating answer with AmhariXLM..."
                    ):

                        answer = generate_answer(
                            question,
                            context,
                            model,
                            sp,
                            device,
                        )

                    if not answer:

                        st.warning(
                            "The model did not generate an answer. "
                            "Try rephrasing your question."
                        )

                    else:

                        st.session_state.history.append({
                            "question": question,
                            "answer": answer,
                            "sources": results,
                        })

                        st.markdown("### Answer")

                        st.markdown(
                            f'<div class="answer-box">'
                            f'{answer}'
                            f'</div>',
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

                        st.caption(
                            "Answers are generated using the "
                            "uploaded documents. Verify important "
                            "legal interpretations against the "
                            "original legislation."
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

    for item in reversed(st.session_state.history[:-1]):

        with st.expander(item["question"]):

            st.write(item["answer"])

            st.markdown("**Sources**")

            for source in item["sources"]:

                st.caption(
                    f"{source['filename']} — "
                    f"Page {source['page']}"
                )
