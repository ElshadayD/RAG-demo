
import gc
import html
import re
import unicodedata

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

MODEL_REPO = "fidelizML/AmhariXLM-0.5B"

N_THREADS = 2

MAX_NEW_TOKENS = 100

# Model context window is 250 tokens.
MODEL_CONTEXT = 250

# Leave room for the generated answer.
MAX_INPUT_TOKENS = MODEL_CONTEXT - MAX_NEW_TOKENS - 1

# Retrieval settings
CHUNK_WORDS = 170
CHUNK_OVERLAP = 30
TOP_K = 4

# Keep the retrieved passages short enough for the model.
MAX_CONTEXT_TOKENS = 85


# ============================================================
# PAGE STYLING
# ============================================================

st.markdown(
    """
    <style>

    /* Main application background */
    .stApp {
        background-color: #f5f7fb !important;
        color: #172b4d !important;
    }

    /* Main content */
    .block-container {
        max-width: 1100px;
        padding-top: 1.8rem;
        padding-bottom: 3rem;
    }

    /* All ordinary text */
    .stApp p,
    .stApp span,
    .stApp label,
    .stApp li,
    .stApp h1,
    .stApp h2,
    .stApp h3,
    .stApp h4,
    .stApp div[data-testid="stMarkdownContainer"] {
        color: #172b4d;
    }

    /* Header */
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

    section[data-testid="stSidebar"] * {
        color: #172b4d !important;
    }

    /* Text input */
    .stTextArea textarea,
    .stTextInput input {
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
        padding: .55rem 1rem;
    }

    .stButton > button:hover {
        background-color: #19477f !important;
        color: #ffffff !important;
    }

    /* Answer container */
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

    .answer-box * {
        color: #172b4d !important;
    }

    /* Source containers */
    div[data-testid="stExpander"] {
        background-color: #ffffff !important;
        border: 1px solid #dce3ec !important;
        border-radius: 8px;
    }

    div[data-testid="stExpander"] * {
        color: #172b4d !important;
    }

    /* File uploader */
    div[data-testid="stFileUploader"] {
        background-color: #ffffff !important;
        border-radius: 8px;
    }

    /* Alerts */
    div[data-testid="stAlert"] p {
        color: #172b4d !important;
    }

    /* Dividers */
    hr {
        border-color: #dce3ec !important;
    }

    </style>
    """,
    unsafe_allow_html=True,
)


# ============================================================
# MODEL DOWNLOAD
# ============================================================

@st.cache_resource(show_spinner="Downloading AmhariXLM-0.5B...")
def download_model_files():

    tokenizer_path = hf_hub_download(
        repo_id=MODEL_REPO,
        filename="tokenizer.model",
    )

    return tokenizer_path


# ============================================================
# MODEL LOADING
# ============================================================

@st.cache_resource(show_spinner="Loading AmhariXLM-0.5B...")
def get_model():

    tokenizer_path = download_model_files()

    sp = spm.SentencePieceProcessor(
        model_file=tokenizer_path
    )

    torch.set_num_threads(N_THREADS)

    model = LlamaForCausalLM.from_pretrained(
        MODEL_REPO,
        torch_dtype=torch.float32,
        low_cpu_mem_usage=True,
    )

    model.to("cpu")
    model.eval()

    im_end_id = sp.piece_to_id("<|im_end|>")

    if im_end_id < 0:
        raise ValueError(
            "The tokenizer does not contain <|im_end|>."
        )

    return model, sp, im_end_id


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
# TF-IDF RETRIEVAL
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
# RETRIEVE RELEVANT DOCUMENTS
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
# BUILD TOKEN-LIMITED LEGAL CONTEXT
# ============================================================

def build_context(results, sp):

    context_parts = []

    used_tokens = 0

    for result in results:

        source = (
            f"[Source: {result['filename']}, "
            f"Page: {result['page']}]\n"
        )

        content = source + result["text"]

        tokens = sp.encode_as_ids(content)

        remaining = MAX_CONTEXT_TOKENS - used_tokens

        if remaining <= 0:
            break

        if len(tokens) > remaining:

            tokens = tokens[:remaining]

        if not tokens:
            continue

        context_parts.append(
            sp.decode(tokens)
        )

        used_tokens += len(tokens)

    return "\n\n".join(context_parts)


# ============================================================
# CHATML PROMPT CONSTRUCTION
# ============================================================

def build_prompt(question, context, sp):

    instruction = (
        "Answer the user's question using the legal "
        "document excerpts. Be clear and concise. "
        "Use the language of the question. "
        "Do not invent laws, articles, or facts. "
        "If the documents do not contain the answer, "
        "say that the information is not available "
        "in the provided documents."
    )

    user_message = (
        f"{instruction}\n\n"
        f"Legal document excerpts:\n"
        f"{context}\n\n"
        f"Question: {question}"
    )

    prompt = (
        f"<|im_start|>user\n"
        f"{user_message}"
        f"\n<|im_end|>\n"
        f"<|im_start|>assistant\n"
    )

    # The model card requires BOS before the ChatML prompt.
    input_ids = (
        [sp.bos_id()]
        + sp.encode_as_ids(prompt)
    )

    # Preserve the beginning of the prompt and respect
    # the strict model context limit.
    input_ids = input_ids[:MAX_INPUT_TOKENS]

    return input_ids


# ============================================================
# GENERATE ANSWER
# ============================================================

@torch.inference_mode()
def generate_answer(
    question,
    context,
    model,
    sp,
    im_end_id,
):

    input_ids = build_prompt(
        question,
        context,
        sp,
    )

    input_tensor = torch.tensor(
        [input_ids],
        dtype=torch.long,
        device="cpu",
    )

    output = model.generate(
        input_tensor,

        max_new_tokens=MAX_NEW_TOKENS,

        do_sample=False,

        repetition_penalty=1.05,

        eos_token_id=[
            model.config.eos_token_id,
            im_end_id,
        ],

        pad_token_id=model.config.pad_token_id,

        use_cache=True,
    )

    generated_ids = output[0][
        len(input_ids):
    ].tolist()

    answer = sp.decode(generated_ids)

    # Remove special tokens.
    answer = answer.replace(
        "<|im_end|>", ""
    )

    answer = answer.replace(
        "<|im_start|>", ""
    )

    answer = answer.replace(
        "<|endoftext|>", ""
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

        st.caption(
            "No documents loaded yet."
        )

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
# MAIN QUESTION ANSWERING INTERFACE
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

                    model, sp, im_end_id = get_model()

                    context = build_context(
                        results,
                        sp,
                    )

                    with st.spinner(
                        "Generating answer with AmhariXLM-0.5B..."
                    ):

                        answer = generate_answer(
                            question,
                            context,
                            model,
                            sp,
                            im_end_id,
                        )

                    if not answer:

                        st.warning(
                            "The model returned an empty answer. "
                            "Try rephrasing your question."
                        )

                    else:

                        st.markdown("### Answer")

                        safe_answer = html.escape(answer)

                        st.markdown(
                            f'<div class="answer-box">'
                            f'{safe_answer}'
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

                        st.session_state.history.append({
                            "question": question,
                            "answer": answer,
                            "sources": results,
                        })

                        st.caption(
                            "AI-generated answers may contain "
                            "errors. Verify legal interpretations "
                            "against the original legislation."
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
