
import re
import gc
import hashlib
from typing import List, Dict, Any

import streamlit as st
import pymupdf
import faiss
import numpy as np
import torch

from sentence_transformers import SentenceTransformer
from transformers import AutoTokenizer, AutoModelForCausalLM


# ============================================================
# CONFIGURATION
# ============================================================

st.set_page_config(
    page_title="Amharic Legal RAG Assistant",
    page_icon="⚖️",
    layout="wide"
)

EMBEDDING_MODEL = (
    "sentence-transformers/"
    "paraphrase-multilingual-MiniLM-L12-v2"
)

GENERATION_MODEL = (
    "rasyosef/Llama-3.2-180M-Amharic-Instruct"
)

CHUNK_SIZE = 180
CHUNK_OVERLAP = 35

TOP_K = 3
MIN_SIMILARITY = 0.25

MAX_INPUT_TOKENS = 1024
MAX_NEW_TOKENS = 160

DEVICE = "cpu"


# ============================================================
# PAGE STYLING
# ============================================================

st.markdown("""
<style>
    .main {
        background-color: #fafafa;
    }

    .block-container {
        max-width: 1100px;
        padding-top: 2rem;
        padding-bottom: 3rem;
    }

    .main-title {
        font-size: 2.1rem;
        font-weight: 700;
        color: #172554;
        margin-bottom: 0.2rem;
    }

    .subtitle {
        color: #64748b;
        font-size: 1rem;
        margin-bottom: 1.5rem;
    }

    .answer-box {
        background: #f0f7ff;
        border-left: 4px solid #2563eb;
        padding: 18px;
        border-radius: 8px;
        line-height: 1.9;
        font-size: 1.05rem;
    }

    .info-box {
        background: #f8fafc;
        padding: 14px;
        border-radius: 8px;
        border: 1px solid #e2e8f0;
    }

    .disclaimer {
        color: #64748b;
        font-size: 0.85rem;
        margin-top: 2rem;
    }
</style>
""", unsafe_allow_html=True)


# ============================================================
# MODEL LOADING
# ============================================================

@st.cache_resource(show_spinner="Loading embedding model...")
def get_embedding_model():

    model = SentenceTransformer(
        EMBEDDING_MODEL,
        device=DEVICE
    )

    return model


@st.cache_resource(show_spinner="Loading Amharic language model...")
def get_generator():

    tokenizer = AutoTokenizer.from_pretrained(
        GENERATION_MODEL
    )

    model = AutoModelForCausalLM.from_pretrained(
        GENERATION_MODEL,
        dtype=torch.float32,
        low_cpu_mem_usage=True
    )

    model.to(DEVICE)
    model.eval()

    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token

    return tokenizer, model


# ============================================================
# PDF EXTRACTION
# ============================================================

def extract_pdf_text(uploaded_file):

    extracted_pages = []

    try:
        pdf = pymupdf.open(
            stream=uploaded_file.getvalue(),
            filetype="pdf"
        )

        for page_number, page in enumerate(pdf, start=1):

            text = page.get_text("text")

            if text and text.strip():

                cleaned = clean_text(text)

                if cleaned:
                    extracted_pages.append({
                        "text": cleaned,
                        "page": page_number,
                        "source": uploaded_file.name
                    })

        pdf.close()

    except Exception as e:
        st.error(
            f"Could not read {uploaded_file.name}: {str(e)}"
        )

    return extracted_pages


# ============================================================
# TEXT CLEANING
# ============================================================

def clean_text(text):

    text = text.replace("\x00", " ")
    text = text.replace("\ufeff", " ")

    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)

    return text.strip()


# ============================================================
# TEXT CHUNKING
# ============================================================

def split_into_chunks(
    text,
    chunk_size=CHUNK_SIZE,
    overlap=CHUNK_OVERLAP
):

    # Split on sentence boundaries while preserving
    # Amharic and English punctuation.

    sentences = re.split(
        r"(?<=[።፤፥!?\.])\s+|\n+",
        text
    )

    sentences = [
        sentence.strip()
        for sentence in sentences
        if sentence.strip()
    ]

    chunks = []
    current_chunk = []
    current_words = 0

    for sentence in sentences:

        words = sentence.split()
        word_count = len(words)

        if not words:
            continue

        if (
            current_words + word_count > chunk_size
            and current_chunk
        ):

            chunks.append(" ".join(current_chunk))

            # Keep some words from the previous chunk.
            previous_words = " ".join(
                current_chunk
            ).split()

            overlap_words = previous_words[-overlap:]

            current_chunk = overlap_words
            current_words = len(overlap_words)

        current_chunk.append(sentence)
        current_words += word_count

    if current_chunk:
        chunks.append(" ".join(current_chunk))

    return chunks


# ============================================================
# DOCUMENT PROCESSING
# ============================================================

def process_documents(uploaded_files):

    all_chunks = []

    for uploaded_file in uploaded_files:

        pages = extract_pdf_text(uploaded_file)

        for page_data in pages:

            page_chunks = split_into_chunks(
                page_data["text"]
            )

            for chunk_number, chunk in enumerate(
                page_chunks,
                start=1
            ):

                if len(chunk.split()) < 5:
                    continue

                all_chunks.append({
                    "text": chunk,
                    "source": page_data["source"],
                    "page": page_data["page"],
                    "chunk": chunk_number
                })

    return all_chunks


# ============================================================
# FAISS INDEX CREATION
# ============================================================

def build_faiss_index(chunks):

    if not chunks:
        raise ValueError(
            "No readable text was found in the uploaded PDFs."
        )

    embedding_model = get_embedding_model()

    texts = [
        chunk["text"]
        for chunk in chunks
    ]

    embeddings = embedding_model.encode(
        texts,
        convert_to_numpy=True,
        normalize_embeddings=True,
        show_progress_bar=False,
        batch_size=16
    )

    embeddings = np.asarray(
        embeddings,
        dtype=np.float32
    )

    dimension = embeddings.shape[1]

    index = faiss.IndexFlatIP(dimension)

    index.add(embeddings)

    return index, chunks


# ============================================================
# RETRIEVAL
# ============================================================

def retrieve_documents(
    question,
    index,
    chunks,
    top_k=TOP_K
):

    embedding_model = get_embedding_model()

    query_embedding = embedding_model.encode(
        [question],
        convert_to_numpy=True,
        normalize_embeddings=True
    )

    query_embedding = np.asarray(
        query_embedding,
        dtype=np.float32
    )

    scores, indices = index.search(
        query_embedding,
        min(top_k, len(chunks))
    )

    results = []

    for score, idx in zip(
        scores[0],
        indices[0]
    ):

        if idx < 0:
            continue

        results.append({
            **chunks[int(idx)],
            "similarity": float(score)
        })

    return results


# ============================================================
# PROMPT CONSTRUCTION
# ============================================================

def build_prompt(question, retrieved_chunks):

    context_parts = []

    for i, item in enumerate(
        retrieved_chunks,
        start=1
    ):

        context_parts.append(
            f"""
[ምንጭ {i}]
የፋይል ስም: {item['source']}
ገጽ: {item['page']}

ይዘት:
{item['text']}
"""
        )

    context = "\n\n".join(context_parts)

    system_prompt = """
አንተ በኢትዮጵያ የሕግ ሰነዶች ላይ
የሚመሰረት የሕግ መረጃ ረዳት ነህ።

የሚከተሉትን መመሪያዎች ተከተል፦

1. መልስህን በአማርኛ ስጥ።
2. በቀረበው ሰነድ ውስጥ ባለው
   መረጃ ላይ ብቻ ተመስርተህ መልስ።
3. በሰነዱ ውስጥ የሌለ መረጃ
   አትፍጠር።
4. መልሱ በሰነዱ ውስጥ ካልተገኘ፣
   ይህን በግልጽ አሳውቅ።
5. መልስህ ግልጽ፣ ተደራጅቶ
   እና በቀጥታ ከጥያቄው ጋር
   የተያያዘ መሆን አለበት።
6. ተገቢ ሲሆን የሕግ አንቀጽ
   ወይም የሰነድ ገጽ ጥቀስ።
7. እርግጠኛ ካልሆንክ
   ግምት ከመስጠት ይልቅ
   የመረጃ እጥረቱን ግለጽ።
"""

    user_prompt = f"""
የተጠቃሚ ጥያቄ:
{question}

ከተጫኑ የሕግ ሰነዶች የተገኘ መረጃ:

{context}

ከላይ በቀረበው መረጃ ብቻ
በመመርኮዝ ጥያቄውን መልስ።
"""

    return system_prompt, user_prompt


# ============================================================
# ANSWER GENERATION
# ============================================================

def generate_answer(question, retrieved_chunks):

    tokenizer, model = get_generator()

    system_prompt, user_prompt = build_prompt(
        question,
        retrieved_chunks
    )

    messages = [
        {
            "role": "system",
            "content": system_prompt
        },
        {
            "role": "user",
            "content": user_prompt
        }
    ]

    # Use the model's own chat template.
    inputs = tokenizer.apply_chat_template(
        messages,
        add_generation_prompt=True,
        tokenize=True,
        return_dict=True,
        return_tensors="pt"
    )

    # Keep the input within the model's context budget.
    input_ids = inputs["input_ids"]

    if input_ids.shape[1] > MAX_INPUT_TOKENS:

        input_ids = input_ids[:, -MAX_INPUT_TOKENS:]

        inputs = {
            "input_ids": input_ids
        }

        if tokenizer.attention_mask is not None:
            inputs["attention_mask"] = torch.ones_like(
                input_ids
            )

    inputs = {
        key: value.to(DEVICE)
        for key, value in inputs.items()
    }

    with torch.inference_mode():

        outputs = model.generate(
            **inputs,
            max_new_tokens=MAX_NEW_TOKENS,
            do_sample=False,
            repetition_penalty=1.1,
            no_repeat_ngram_size=3,
            pad_token_id=tokenizer.pad_token_id,
            eos_token_id=tokenizer.eos_token_id
        )

    input_length = inputs["input_ids"].shape[1]

    generated_tokens = outputs[
        0,
        input_length:
    ]

    answer = tokenizer.decode(
        generated_tokens,
        skip_special_tokens=True
    )

    return answer.strip()


# ============================================================
# SESSION STATE
# ============================================================

if "faiss_index" not in st.session_state:
    st.session_state.faiss_index = None

if "chunks" not in st.session_state:
    st.session_state.chunks = []

if "processed_hash" not in st.session_state:
    st.session_state.processed_hash = None

if "chat_history" not in st.session_state:
    st.session_state.chat_history = []


# ============================================================
# APPLICATION HEADER
# ============================================================

st.markdown(
    '<div class="main-title">⚖️ የአማርኛ የሕግ ረዳት</div>',
    unsafe_allow_html=True
)

st.markdown(
    '<div class="subtitle">'
    'Ask questions about your uploaded Ethiopian legal documents.'
    '</div>',
    unsafe_allow_html=True
)

st.divider()


# ============================================================
# SIDEBAR: DOCUMENT UPLOAD
# ============================================================

with st.sidebar:

    st.header("📄 Legal Documents")

    uploaded_files = st.file_uploader(
        "Upload your legal PDF documents",
        type=["pdf"],
        accept_multiple_files=True
    )

    process_button = st.button(
        "Process Documents",
        width="stretch",
        disabled=not uploaded_files
    )

    if uploaded_files:

        st.caption(
            f"{len(uploaded_files)} PDF file(s) selected."
        )

    if process_button:

        file_hash = hashlib.sha256(
            b"".join(
                file.getvalue()
                for file in uploaded_files
            )
        ).hexdigest()

        with st.spinner(
            "Extracting text and building the search index..."
        ):

            try:

                chunks = process_documents(
                    uploaded_files
                )

                index, chunks = build_faiss_index(
                    chunks
                )

                st.session_state.faiss_index = index
                st.session_state.chunks = chunks
                st.session_state.processed_hash = file_hash
                st.session_state.chat_history = []

                st.success(
                    f"Successfully indexed {len(chunks)} text chunks."
                )

            except Exception as e:

                st.error(
                    f"Document processing failed: {str(e)}"
                )

    st.divider()

    if st.session_state.faiss_index is not None:

        st.success("Documents are ready.")

        st.metric(
            "Indexed text chunks",
            len(st.session_state.chunks)
        )

        if st.button(
            "Clear Documents",
            width="stretch"
        ):

            st.session_state.faiss_index = None
            st.session_state.chunks = []
            st.session_state.processed_hash = None
            st.session_state.chat_history = []

            gc.collect()
            st.rerun()


# ============================================================
# MAIN QUESTION-ANSWERING INTERFACE
# ============================================================

st.subheader("03 · Ask a legal question")

if st.session_state.faiss_index is None:

    st.info(
        "Upload your legal PDF documents using the sidebar "
        "and click Process Documents before asking questions."
    )

else:

    question = st.text_area(
        "Your question",
        placeholder="ለምሳሌ፦ የመደመር ታላቁ ስትራቴጂ ምንድን ነው?",
        height=100
    )

    ask_button = st.button(
        "Get Answer",
        type="primary",
        width="stretch"
    )

    if ask_button:

        if not question.strip():

            st.warning("Please enter a question.")

        else:

            try:

                with st.spinner(
                    "Searching the legal documents..."
                ):

                    retrieved = retrieve_documents(
                        question,
                        st.session_state.faiss_index,
                        st.session_state.chunks
                    )

                if (
                    not retrieved
                    or retrieved[0]["similarity"] < MIN_SIMILARITY
                ):

                    st.warning(
                        "በተጫኑት ሰነዶች ውስጥ "
                        "ለዚህ ጥያቄ በቂ ተዛማጅ መረጃ "
                        "አልተገኘም።"
                    )

                else:

                    with st.spinner(
                        "Generating an Amharic answer..."
                    ):

                        answer = generate_answer(
                            question,
                            retrieved
                        )

                    if not answer:

                        st.warning(
                            "The model returned an empty answer. "
                            "Please try a shorter question."
                        )

                    else:

                        st.markdown("### መልስ")

                        st.markdown(
                            f'<div class="answer-box">'
                            f'{answer}'
                            f'</div>',
                            unsafe_allow_html=True
                        )

                        st.session_state.chat_history.append({
                            "question": question,
                            "answer": answer
                        })

                        st.markdown("### 📚 Sources")

                        source_rows = []

                        for item in retrieved:

                            source_rows.append({
                                "Document": item["source"],
                                "Page": item["page"],
                                "Similarity": round(
                                    item["similarity"], 3
                                )
                            })

                        st.dataframe(
                            source_rows,
                            width="stretch",
                            hide_index=True
                        )

                        with st.expander(
                            "View retrieved document passages"
                        ):

                            for i, item in enumerate(
                                retrieved,
                                start=1
                            ):

                                st.markdown(
                                    f"**Passage {i}: "
                                    f"{item['source']} "
                                    f"(Page {item['page']})**"
                                )

                                st.write(item["text"])

                                st.caption(
                                    "Similarity: "
                                    f"{item['similarity']:.3f}"
                                )

                                st.divider()

            except Exception as e:

                st.error(
                    f"Answer generation failed: {str(e)}"
                )

                st.exception(e)


# ============================================================
# PREVIOUS QUESTIONS
# ============================================================

if st.session_state.chat_history:

    st.divider()

    with st.expander("Previous questions"):

        for item in reversed(
            st.session_state.chat_history
        ):

            st.markdown(
                f"**ጥያቄ:** {item['question']}"
            )

            st.markdown(
                f"**መልስ:** {item['answer']}"
            )

            st.divider()


# ============================================================
# DISCLAIMER
# ============================================================

st.markdown(
    """
    <div class="disclaimer">
    This application provides document-based legal information
    for research and informational purposes only. It does not
    replace professional legal advice. Answers should be verified
    against the original legal documents.
    </div>
    """,
    unsafe_allow_html=True
)
