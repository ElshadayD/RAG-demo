import os
import re
import uuid
import tempfile
from typing import Any, Dict, List

import streamlit as st
import faiss
import numpy as np
import pymupdf
import torch

from sentence_transformers import SentenceTransformer
from transformers import AutoTokenizer, AutoModel
from peft import PeftModel


# ============================================================
# CONFIGURATION
# ============================================================

EMBEDDINGS_MODEL = os.getenv(
    "EMBEDDINGS_MODEL",
    "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2",
)

# This Amharic model is a PEFT/LoRA adapter, not a complete model.
# Its adapter_config.json contains a machine-specific base-model path, so
# load the same base model from its public Hugging Face repository instead.
GENERATION_ADAPTER = os.getenv(
    "GENERATION_ADAPTER", "b1n1yam/qwen-amh-2b"
)
GENERATION_BASE_MODEL = os.getenv(
    "GENERATION_BASE_MODEL", "unsloth/Qwen3.5-2B"
)

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

CPU_THREADS = max(1, min(4, os.cpu_count() or 1))

if DEVICE == "cpu":
    try:
        torch.set_num_threads(
            int(os.environ.get("OMP_NUM_THREADS", CPU_THREADS))
        )
    except RuntimeError:
        pass

os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")

CHUNK_SIZE = 180
CHUNK_OVERLAP = 35

TOP_K = 5
DEFAULT_MIN_SCORE = 0.15

MAX_GEN_TOKENS = 256
MAX_CONTEXT_TOKENS = 3500

NOT_FOUND = (
    "በተጫኑት ሰነዶች ውስጥ "
    "ለዚህ ጥያቄ ተዛማጅ መረጃ አልተገኘም።"
)

st.set_page_config(
    page_title="Amharic Legal Knowledge Assistant",
    page_icon="⚖️",
    layout="wide",
)


# ============================================================
# MODEL LOADING
# ============================================================

@st.cache_resource(
    show_spinner="Loading multilingual embedding model..."
)
def get_embedder():

    return SentenceTransformer(
        EMBEDDINGS_MODEL,
        device=DEVICE
    )


@st.cache_resource(
    show_spinner="Loading Amharic language model..."
)
def get_generator():
    """Load the public Qwen base model and attach the Amharic LoRA adapter."""
    try:
        tokenizer = AutoTokenizer.from_pretrained(
            GENERATION_BASE_MODEL,
            trust_remote_code=True,
        )

        if tokenizer.pad_token_id is None and tokenizer.eos_token_id is not None:
            tokenizer.pad_token = tokenizer.eos_token

        dtype = torch.float16 if DEVICE == "cuda" else torch.float32
        load_kwargs = {
            "torch_dtype": dtype,
            "low_cpu_mem_usage": True,
            "trust_remote_code": True,
        }

        if DEVICE == "cuda":
            load_kwargs["device_map"] = "auto"

        # AutoModel is intentional: this Qwen3.5 base uses the
        # Qwen3_5ForConditionalGeneration architecture.
        base_model = AutoModel.from_pretrained(
            GENERATION_BASE_MODEL,
            **load_kwargs,
        )

        # Passing base_model explicitly prevents PEFT from trying to load the
        # invalid /leonardo_scratch/... path saved in adapter_config.json.
        model = PeftModel.from_pretrained(
            base_model,
            GENERATION_ADAPTER,
            is_trainable=False,
        )

        if DEVICE == "cpu":
            model.to("cpu")

        model.eval()
        return tokenizer, model

    except Exception as exc:
        raise RuntimeError(
            "Model loading failed. Confirm internet access and install the "
            "requirements.txt dependencies. The app loads base model "
            f"'{GENERATION_BASE_MODEL}' and adapter '{GENERATION_ADAPTER}'. "
            f"Original error: {exc}"
        ) from exc


# ============================================================
# PDF EXTRACTION
# ============================================================

def clean_text(text: str) -> str:

    text = text.replace("\r\n", "\n")
    text = text.replace("\r", "\n")

    text = re.sub(
        r"[\x00-\x08\x0B\x0C\x0E-\x1F]",
        " ",
        text
    )

    return re.sub(r"\s+", " ", text).strip()


def extract_text_from_pdf(pdf_path: str):

    pages = []

    with pymupdf.open(pdf_path) as document:

        for page_number, page in enumerate(
            document,
            start=1
        ):

            text = clean_text(
                page.get_text("text")
            )

            if text:

                pages.append({
                    "page": page_number,
                    "text": text,
                    "source_file": os.path.basename(
                        pdf_path
                    )
                })

    return pages


# ============================================================
# SENTENCE SPLITTING AND CHUNKING
# ============================================================

def sentence_split_amharic(text: str):

    return [
        part.strip()
        for part in re.split(
            r"(?<=[።፤!?])\s+|\n+",
            text
        )
        if part.strip()
    ]


def chunk_text(pages):

    chunks = []

    for page in pages:

        sentences = sentence_split_amharic(
            page["text"]
        )

        start = 0

        while start < len(sentences):

            selected = []
            word_count = 0
            end = start

            while end < len(sentences):

                sentence_words = len(
                    sentences[end].split()
                )

                if (
                    selected
                    and word_count + sentence_words
                    > CHUNK_SIZE
                ):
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

            while (
                next_start > start
                and overlap_words < CHUNK_OVERLAP
            ):

                next_start -= 1

                overlap_words += len(
                    sentences[next_start].split()
                )

            start = max(
                start + 1,
                next_start
            )

    return chunks


# ============================================================
# EMBEDDINGS
# ============================================================

def embed_texts(
    embedder,
    texts,
    progress=None,
    progress_start=0.0,
    progress_end=1.0,
    description="Generating embeddings"
):

    if not texts:
        raise ValueError("No text to encode.")

    batch_size = 64 if DEVICE == "cuda" else 16

    batches = []

    total_batches = (
        len(texts) + batch_size - 1
    ) // batch_size

    for batch_number, start in enumerate(
        range(0, len(texts), batch_size),
        start=1
    ):

        batch = texts[
            start:start + batch_size
        ]

        encoded = embedder.encode(
            batch,
            batch_size=batch_size,
            show_progress_bar=False,
            convert_to_numpy=True,
            normalize_embeddings=True
        )

        batches.append(
            np.asarray(
                encoded,
                dtype=np.float32
            )
        )

        if progress is not None:

            fraction = (
                batch_number / total_batches
            )

            current = (
                progress_start
                + (
                    progress_end - progress_start
                ) * fraction
            )

            progress(
                current,
                f"{description}: "
                f"{batch_number}/{total_batches}"
            )

    return np.ascontiguousarray(
        np.concatenate(batches, axis=0),
        dtype=np.float32
    )


# ============================================================
# FAISS INDEX
# ============================================================

def build_faiss_store(
    embedder,
    chunks,
    progress=None
):

    if not chunks:

        raise ValueError(
            "No readable text found in uploaded PDFs."
        )

    texts = [
        chunk["text"]
        for chunk in chunks
    ]

    vectors = embed_texts(
        embedder,
        texts,
        progress=progress,
        progress_start=0.52,
        progress_end=0.94,
        description="Creating document embeddings"
    )

    if progress is not None:

        progress(
            0.96,
            "Creating FAISS similarity index..."
        )

    index = faiss.IndexFlatIP(
        vectors.shape[1]
    )

    index.add(vectors)

    return {
        "index": index,
        "metadata": chunks,
        "count": len(chunks)
    }


# ============================================================
# PROMPT CONSTRUCTION
# ============================================================

def construct_messages(
    query,
    retrieved,
    tokenizer
):

    system_prompt = """
እርስዎ በአማርኛ የሚመልሱ
የሕግ ሰነዶች ጥያቄና መልስ ረዳት ነዎት።

የሚከተሉትን መመሪያዎች ይከተሉ፦

1. በተሰጠው የሰነድ ይዘት ላይ ብቻ
   በመመርኮዝ ይመልሱ።

2. ከሰነዱ ውጭ ያለ መረጃ አትፍጠሩ።

3. በግልጽ፣ በትክክለኛና
   በተፈጥሯዊ አማርኛ ይጻፉ።

4. ጥያቄውን በቀጥታ ይመልሱ።
   ከጥያቄው ጋር ያልተያያዘ
   ማብራሪያ አይጨምሩ።

5. መረጃው በሰነዱ ውስጥ ከሌለ
   እንዳልተገኘ ይግለጹ።

6. ከተቻለ የሕጉን አንቀጽ
   ወይም የሰነዱን ገጽ ይጥቀሱ።

7. ሙሉ እና ትርጉም ያላቸው
   ዓረፍተ ነገሮችን ብቻ ይጠቀሙ።
"""

    context_parts = []

    # Reserve tokens for the system prompt,
    # question and generated answer.
    question_tokens = len(
        tokenizer.encode(
            query,
            add_special_tokens=False
        )
    )

    system_tokens = len(
        tokenizer.encode(
            system_prompt,
            add_special_tokens=False
        )
    )

    available_tokens = max(
        256,
        MAX_CONTEXT_TOKENS
        - question_tokens
        - system_tokens
        - MAX_GEN_TOKENS
        - 150
    )

    used_tokens = 0

    for i, result in enumerate(
        retrieved,
        start=1
    ):

        meta = result["meta"]

        passage = (
            f"ምንጭ {i}\n"
            f"ፋይል: {meta['source']}\n"
            f"ገጽ: {meta['page']}\n"
            f"ይዘት:\n{meta['text']}"
        )

        passage_tokens = tokenizer.encode(
            passage,
            add_special_tokens=False
        )

        remaining = (
            available_tokens - used_tokens
        )

        if remaining <= 0:
            break

        if len(passage_tokens) > remaining:

            passage_tokens = passage_tokens[
                :remaining
            ]

            passage = tokenizer.decode(
                passage_tokens,
                skip_special_tokens=True
            )

        context_parts.append(passage)

        used_tokens += len(passage_tokens)

    context = "\n\n".join(context_parts)

    user_prompt = f"""
የሰነድ ይዘት፦

{context}

የተጠየቀው ጥያቄ፦

{query}

ከላይ ባለው የሰነድ ይዘት ብቻ
በመመርኮዝ መልስዎን በአማርኛ ይጻፉ።

መልስ፦
"""

    return [
        {
            "role": "system",
            "content": system_prompt
        },
        {
            "role": "user",
            "content": user_prompt
        }
    ]


# ============================================================
# ANSWER GENERATION
# ============================================================

def generate_answer(
    tokenizer,
    generator_model,
    messages
):

    try:

        if tokenizer.chat_template:

            model_inputs = tokenizer.apply_chat_template(
                messages,
                tokenize=True,
                add_generation_prompt=True,
                return_dict=True,
                return_tensors="pt"
            )

        else:

            plain_prompt = (
                messages[0]["content"]
                + "\n\n"
                + messages[1]["content"]
            )

            model_inputs = tokenizer(
                plain_prompt,
                return_tensors="pt"
            )

    except Exception as exc:

        raise RuntimeError(
            f"Prompt formatting failed: {exc}"
        )

    model_device = next(
        generator_model.parameters()
    ).device

    model_inputs = {
        key: value.to(model_device)
        for key, value in model_inputs.items()
    }

    input_length = (
        model_inputs["input_ids"].shape[1]
    )

    with torch.inference_mode():

        output_ids = generator_model.generate(
            **model_inputs,
            max_new_tokens=MAX_GEN_TOKENS,
            do_sample=False,
            repetition_penalty=1.10,
            no_repeat_ngram_size=3,
            use_cache=True,
            pad_token_id=(
                tokenizer.pad_token_id
                if tokenizer.pad_token_id is not None
                else tokenizer.eos_token_id
            ),
            eos_token_id=tokenizer.eos_token_id
        )

    answer = tokenizer.decode(
        output_ids[0][input_length:],
        skip_special_tokens=True
    ).strip()

    if not answer:

        return (
            "ይቅርታ፣ ትክክለኛ መልስ "
            "ማመንጨት አልተቻለም።"
        )

    return answer


# ============================================================
# STREAMLIT PROGRESS
# ============================================================

class Progress:

    def __init__(self, container):

        self.bar = container.progress(0.0)
        self.text = container.empty()

    def __call__(self, fraction, desc=""):

        self.bar.progress(
            min(max(float(fraction), 0.0), 1.0)
        )

        self.text.caption(desc)

    def clear(self):

        self.bar.empty()
        self.text.empty()


# ============================================================
# INDEX BUILDING
# ============================================================

def build_index(
    uploaded_files,
    container
):

    progress = Progress(container)

    progress(
        0.02,
        "Preparing multilingual embedding model..."
    )

    embedder = get_embedder()

    all_pages = []

    total = len(uploaded_files)

    with tempfile.TemporaryDirectory() as tmp:

        for i, up in enumerate(uploaded_files):

            path = os.path.join(
                tmp,
                os.path.basename(up.name)
            )

            with open(path, "wb") as f:

                f.write(up.getbuffer())

            progress(
                0.05 + 0.30 * (i / total),
                f"Extracting PDF {i + 1}/{total}"
            )

            extracted = extract_text_from_pdf(path)

            all_pages.extend(extracted)

    if not all_pages:

        raise ValueError(
            "No selectable PDF text found. "
            "Scanned PDFs require OCR."
        )

    progress(
        0.40,
        "Cleaning and splitting document text..."
    )

    chunks = chunk_text(all_pages)

    if not chunks:

        raise ValueError(
            "No readable text chunks were created."
        )

    progress(
        0.50,
        f"Prepared {len(chunks)} chunks."
    )

    store = build_faiss_store(
        embedder,
        chunks,
        progress=progress
    )

    store["summary"] = (
        f"{total} PDF(s) · "
        f"{len(all_pages)} pages · "
        f"{len(chunks)} chunks\n\n"
        f"Files: "
        f"{', '.join(up.name for up in uploaded_files)}"
    )

    progress.clear()

    return store


# ============================================================
# QUESTION ANSWERING
# ============================================================

def answer_question(
    question,
    store,
    container,
    min_score=DEFAULT_MIN_SCORE
):

    progress = Progress(container)

    embedder = get_embedder()

    progress(
        0.10,
        "Encoding your question..."
    )

    query_vector = embed_texts(
        embedder,
        [question]
    )

    progress(
        0.30,
        "Searching document index..."
    )

    k = min(
        TOP_K,
        store["index"].ntotal
    )

    scores, indices = store["index"].search(
        query_vector,
        k
    )

    retrieved = [
        {
            "meta": store["metadata"][idx],
            "score": float(score)
        }
        for score, idx in zip(
            scores[0].tolist(),
            indices[0].tolist()
        )
        if idx >= 0
    ]

    rows = [
        {
            "#": i,
            "Source file": r["meta"]["source"],
            "Page": r["meta"]["page"],
            "Similarity": round(r["score"], 4),
            "Retrieved text": r["meta"]["text"][:700]
        }
        for i, r in enumerate(
            retrieved,
            start=1
        )
    ]

    if (
        not retrieved
        or retrieved[0]["score"] < min_score
    ):

        progress.clear()

        return NOT_FOUND, rows

    progress(
        0.45,
        "Loading Amharic generation model..."
    )

    tokenizer, model = get_generator()

    progress(
        0.65,
        "Preparing retrieved context..."
    )

    messages = construct_messages(
        question,
        retrieved,
        tokenizer
    )

    progress(
        0.80,
        "Generating Amharic answer..."
    )

    answer = generate_answer(
        tokenizer,
        model,
        messages
    )

    progress.clear()

    return answer, rows


# ============================================================
# STYLING
# ============================================================

st.markdown("""
<style>

.block-container {
    max-width: 1250px;
    padding-top: 2rem;
}

#main-header {
    text-align: center;
    padding: 34px 20px 26px;
    border-radius: 18px;
    background: linear-gradient(
        135deg, #102b46, #176b87
    );
    color: white;
    margin-bottom: 22px;
}

#main-header h1 {
    font-size: 32px;
    font-weight: 750;
    margin: 0 0 10px;
    color: white;
}

#main-header p {
    color: #e0f2fe;
    font-size: 15px;
    margin: 4px 0;
}

div.stButton > button[kind="primary"] {
    background: linear-gradient(
        90deg, #087e8b, #145da0
    );
    border: none;
    color: white;
    font-weight: 700;
    min-height: 46px;
    border-radius: 10px;
}

#disclaimer {
    text-align: center;
    font-size: 12px;
    color: #8995a3;
    padding: 20px;
}

footer {
    visibility: hidden;
}

</style>

<div id="main-header">

<h1>Amharic Legal Knowledge Assistant</h1>

<p>
Retrieval-Augmented Generation for Amharic legal documents
</p>

<p>
<b>Research Demonstration</b>
&nbsp;|&nbsp; FAISS
&nbsp;|&nbsp; Sentence Transformers
&nbsp;|&nbsp; Qwen Amharic 2B
</p>

</div>
""", unsafe_allow_html=True)


# ============================================================
# SESSION STATE
# ============================================================

ss = st.session_state

ss.setdefault("store", None)
ss.setdefault("messages", [])
ss.setdefault("sources", [])


# ============================================================
# APPLICATION INFORMATION
# ============================================================

st.info(
    "⚡ Models load only when needed. "
    "The embedding model loads during indexing, "
    "and the Amharic generation model loads "
    "when you ask your first question."
)


# ============================================================
# SIDEBAR
# ============================================================

with st.sidebar:

    st.markdown("### 01 · Upload legal documents")

    pdfs = st.file_uploader(
        "Legal PDF documents",
        type=["pdf"],
        accept_multiple_files=True
    )

    build_slot = st.container()

    if st.button(
        "Build Document Index",
        type="primary",
        use_container_width=True
    ):

        if not pdfs:

            st.error(
                "እባክዎ ቢያንስ አንድ PDF ፋይል ይጫኑ።"
            )

        else:

            try:

                ss.store = build_index(
                    pdfs,
                    build_slot
                )

                ss.messages = []
                ss.sources = []

            except Exception as exc:

                ss.store = None

                st.error(
                    f"Index creation failed: {exc}"
                )

    if ss.store:

        st.success(
            "Index built successfully.\n\n"
            + ss.store["summary"]
        )

    else:

        st.caption(
            "Upload searchable PDFs and build the index."
        )

    min_score = st.slider(
        "Minimum similarity to answer",
        0.0,
        0.8,
        DEFAULT_MIN_SCORE,
        0.05
    )

    st.markdown("### 02 · About the system")

    st.markdown(
        "- **Embeddings:** Multilingual MiniLM\n"
        "- **Retrieval:** FAISS cosine similarity\n"
        "- **Generation:** Qwen3.5 base + Amharic LoRA adapter\n"
        "- **Top passages:** 5\n"
        "- **Chunking:** 180 words\n"
        "- **Overlap:** Approximately 35 words"
    )


# ============================================================
# CHAT INTERFACE
# ============================================================

st.markdown("### 03 · Ask a legal question")

if not ss.messages:

    st.caption(
        "Upload your legal PDFs and build the index "
        "to start asking questions."
    )

for message in ss.messages:

    with st.chat_message(message["role"]):

        st.markdown(message["content"])


if ss.messages and st.button("Clear conversation"):

    ss.messages = []
    ss.sources = []

    st.rerun()


question = st.chat_input(
    "ጥያቄዎን በአማርኛ ይጻፉ...",
    disabled=ss.store is None
)


if question and question.strip():

    question = question.strip()

    ss.messages.append({
        "role": "user",
        "content": question
    })

    with st.chat_message("user"):

        st.markdown(question)

    with st.chat_message("assistant"):

        slot = st.container()

        try:

            answer, ss.sources = answer_question(
                question,
                ss.store,
                slot,
                min_score
            )

        except Exception as exc:

            answer = (
                f"መልስ ማመንጨት አልተሳካም፦ {exc}"
            )

            ss.sources = []

        st.markdown(answer)

    ss.messages.append({
        "role": "assistant",
        "content": answer
    })


# ============================================================
# RETRIEVED SOURCES
# ============================================================

with st.expander(
    "Retrieved document sources",
    expanded=False
):

    if ss.sources:

        st.caption(
            "Evidence retrieved for the latest question."
        )

        st.dataframe(
            ss.sources,
            hide_index=True,
            use_container_width=True
        )

    else:

        st.caption(
            "Sources will appear here after asking a question."
        )


# ============================================================
# RESEARCH INFORMATION
# ============================================================

with st.expander(
    "About this research demonstration",
    expanded=False
):

    st.markdown("""
**Pipeline:**

PDF extraction → Text cleaning → Sentence-aware chunking
→ Multilingual embeddings → FAISS retrieval
→ Amharic answer generation.

**Generation base model:**
`unsloth/Qwen3.5-2B`

**Amharic LoRA adapter:**
`b1n1yam/qwen-amh-2b`

**Embedding model:**
`sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2`

The document index is created from PDFs uploaded during
the current browser session.

Scanned PDFs require OCR before indexing.
""")

st.markdown("""
<div id="disclaimer">

<b>Legal Disclaimer</b><br>

This application is an experimental research demonstration,
not a substitute for advice from a qualified legal professional.

Answers are generated from uploaded documents and may be
incomplete or incorrect. Always verify the original documents.

</div>
""", unsafe_allow_html=True)
