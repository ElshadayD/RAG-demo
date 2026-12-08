import re
import gc
import html
import hashlib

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

EMBEDDING_MODEL = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
GENERATION_MODEL = "rasyosef/Llama-3.2-180M-Amharic-Instruct"

CHUNK_SIZE = 180
CHUNK_OVERLAP = 35

TOP_K = 5
MIN_SIMILARITY = 0.20

# Keep the full prompt within the model's input budget.
# Retrieved passages are reduced before the system instructions
# or user's question are ever truncated.
MAX_INPUT_TOKENS = 1024
MAX_NEW_TOKENS = 200

DEVICE = "cpu"


# ============================================================
# PAGE STYLING
# ============================================================

st.markdown(
    """
    <style>
        .stApp {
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
            color: #172554 !important;
            margin-bottom: 0.2rem;
        }

        .subtitle {
            color: #475569 !important;
            font-size: 1rem;
            margin-bottom: 1.5rem;
        }

        .answer-box {
            background-color: #f0f7ff !important;
            color: #172554 !important;
            border-left: 4px solid #2563eb;
            padding: 18px;
            border-radius: 8px;
            line-height: 1.9;
            font-size: 1.05rem;
            overflow-wrap: anywhere;
        }

        .answer-box,
        .answer-box p,
        .answer-box span,
        .answer-box div {
            color: #172554 !important;
        }

        .disclaimer {
            color: #475569 !important;
            font-size: 0.85rem;
            margin-top: 2rem;
        }
    </style>
    """,
    unsafe_allow_html=True
)


# ============================================================
# MODEL LOADING
# ============================================================

@st.cache_resource(show_spinner="Loading embedding model...")
def get_embedding_model():
    return SentenceTransformer(
        EMBEDDING_MODEL,
        device=DEVICE
    )


@st.cache_resource(show_spinner="Loading Amharic language model...")
def get_generator():
    tokenizer = AutoTokenizer.from_pretrained(GENERATION_MODEL)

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
# TEXT CLEANING AND PDF EXTRACTION
# ============================================================

def clean_text(text):
    """Normalize extracted PDF text without removing Amharic characters."""
    if not text:
        return ""

    text = text.replace("\x00", " ")
    text = text.replace("\ufeff", " ")
    text = text.replace("\u00a0", " ")
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)

    return text.strip()


def extract_pdf_text(uploaded_file):
    """Extract selectable text from every PDF page."""
    extracted_pages = []

    try:
        pdf_bytes = uploaded_file.getvalue()
        pdf = pymupdf.open(stream=pdf_bytes, filetype="pdf")

        for page_number, page in enumerate(pdf, start=1):
            page_text = clean_text(page.get_text("text"))

            if page_text:
                extracted_pages.append({
                    "text": page_text,
                    "page": page_number,
                    "source": uploaded_file.name
                })

        pdf.close()

    except Exception as exc:
        st.error(f"Could not read {uploaded_file.name}: {exc}")

    return extracted_pages


# ============================================================
# TEXT CHUNKING
# ============================================================

def split_into_chunks(text, chunk_size=CHUNK_SIZE, overlap=CHUNK_OVERLAP):
    """
    Split page text into overlapping, sentence-aware chunks.
    Very long sentences are split by words so they are not lost.
    """
    sentences = re.split(r"(?<=[።፤፥!?፡.])\s+|\n+", text)
    sentences = [part.strip() for part in sentences if part.strip()]

    chunks = []
    current_parts = []
    current_word_count = 0

    for sentence in sentences:
        words = sentence.split()

        if not words:
            continue

        # Split unusually long sentences into manageable pieces.
        if len(words) > chunk_size:
            if current_parts:
                chunks.append(" ".join(current_parts))
                current_parts = []
                current_word_count = 0

            step = max(1, chunk_size - overlap)
            for start in range(0, len(words), step):
                piece = words[start:start + chunk_size]
                if piece:
                    chunks.append(" ".join(piece))
            continue

        if current_word_count + len(words) > chunk_size and current_parts:
            previous_text = " ".join(current_parts)
            chunks.append(previous_text)

            overlap_words = previous_text.split()[-overlap:] if overlap else []
            current_parts = [" ".join(overlap_words)] if overlap_words else []
            current_word_count = len(overlap_words)

        current_parts.append(sentence)
        current_word_count += len(words)

    if current_parts:
        final_chunk = " ".join(current_parts).strip()
        if final_chunk:
            chunks.append(final_chunk)

    # Remove accidental duplicates while preserving order.
    unique_chunks = []
    seen = set()

    for chunk in chunks:
        normalized = re.sub(r"\s+", " ", chunk).strip()
        if normalized and normalized not in seen:
            unique_chunks.append(normalized)
            seen.add(normalized)

    return unique_chunks


def process_documents(uploaded_files):
    all_chunks = []

    for uploaded_file in uploaded_files:
        pages = extract_pdf_text(uploaded_file)

        for page_data in pages:
            page_chunks = split_into_chunks(page_data["text"])

            for chunk_number, chunk in enumerate(page_chunks, start=1):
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
# FAISS INDEX
# ============================================================

def build_faiss_index(chunks):
    if not chunks:
        raise ValueError(
            "No readable text was extracted. If the PDF is scanned, "
            "it needs OCR before it can be searched."
        )

    embedding_model = get_embedding_model()
    texts = [chunk["text"] for chunk in chunks]

    embeddings = embedding_model.encode(
        texts,
        convert_to_numpy=True,
        normalize_embeddings=True,
        show_progress_bar=False,
        batch_size=16
    )

    embeddings = np.asarray(embeddings, dtype=np.float32)

    index = faiss.IndexFlatIP(embeddings.shape[1])
    index.add(embeddings)

    return index, chunks


# ============================================================
# HYBRID DOCUMENT RETRIEVAL
# ============================================================

def lexical_overlap(question, passage):
    """
    Small lexical signal to complement multilingual semantic similarity.
    This is especially useful when a question repeats names or terms
    that appear verbatim in an Amharic document.
    """
    question_terms = {
        term for term in re.findall(r"\w+", question.lower())
        if len(term) > 1
    }
    passage_terms = {
        term for term in re.findall(r"\w+", passage.lower())
        if len(term) > 1
    }

    if not question_terms or not passage_terms:
        return 0.0

    return len(question_terms & passage_terms) / len(question_terms)


def retrieve_documents(question, index, chunks, top_k=TOP_K):
    if not chunks:
        return []

    embedding_model = get_embedding_model()

    query_embedding = embedding_model.encode(
        [question],
        convert_to_numpy=True,
        normalize_embeddings=True
    )
    query_embedding = np.asarray(query_embedding, dtype=np.float32)

    # Retrieve more candidates first, then combine semantic and lexical signals.
    candidate_count = min(max(top_k * 3, 10), len(chunks))
    scores, indices = index.search(query_embedding, candidate_count)

    results = []

    for semantic_score, idx in zip(scores[0], indices[0]):
        if idx < 0:
            continue

        item = dict(chunks[int(idx)])
        lexical_score = lexical_overlap(question, item["text"])

        item["similarity"] = float(semantic_score)
        item["lexical_score"] = float(lexical_score)
        item["combined_score"] = (
            0.85 * float(semantic_score) +
            0.15 * float(lexical_score)
        )

        results.append(item)

    results.sort(key=lambda item: item["combined_score"], reverse=True)

    # Avoid returning near-identical chunks from the same page.
    selected = []
    selected_texts = set()

    for item in results:
        normalized = re.sub(r"\s+", " ", item["text"]).strip()

        if normalized in selected_texts:
            continue

        selected.append(item)
        selected_texts.add(normalized)

        if len(selected) >= top_k:
            break

    return selected


# ============================================================
# AMHARIC RAG PROMPT
# ============================================================

SYSTEM_PROMPT = """
አንተ በተጠቃሚው በሚጭነው ሰነድ ላይ ተመስርተህ
የምትመልስ የአማርኛ የሰነድ ትንተና ረዳት ነህ።

አስፈላጊ መመሪያዎች፦
1. የተጠቃሚውን ጥያቄ በጥንቃቄ አንብብ።
2. ከታች በቀረቡት የሰነድ ክፍሎች ውስጥ ጥያቄውን
   በቀጥታ የሚመልሰውን መረጃ ፈልግ።
3. መልስህን በቀረበው ሰነድ ላይ ብቻ አተኩር።
4. በሰነዱ ውስጥ የሌሉ ስሞችን፣ ቀኖችን፣ ቁጥሮችን፣
   የሕግ አንቀጾችን ወይም እውነታዎችን አትፍጠር።
5. በርካታ የሰነድ ክፍሎች አስፈላጊ ከሆኑ መረጃውን
   አጣምርና በተደራጀ መልኩ አቅርብ።
6. ጥያቄው ማብራሪያ ከጠየቀ በሰነዱ የተገለጸውን
   ትርጉም ሳትቀይር አብራራ።
7. ጥያቄው ማጠቃለያ ከጠየቀ የተጠየቀውን ክፍል
   ብቻ አጠቃልል።
8. ጥያቄው እንደገና መጻፍ ወይም ማሻሻል ከጠየቀ
   የመጀመሪያውን ትርጉም ሳትቀይር አሻሽል።
9. በሰነዱ ውስጥ መልሱ ካልተገኘ ወይም በቂ መረጃ
   ከሌለ ይህን በግልጽ ተናገር።
10. በተቻለ መጠን የምንጩን ገጽ ጥቀስ።
11. መልስህ በተፈጥሯዊ፣ ግልጽና ትክክለኛ አማርኛ ይሁን።

ከሰነዱ የተገኘውን መረጃ ብቻ ተጠቅመህ መልስ።
"""


def build_messages(question, retrieved_chunks):
    context_parts = []

    for number, item in enumerate(retrieved_chunks, start=1):
        context_parts.append(
            f"[ምንጭ {number} | ፋይል: {item['source']} | ገጽ: {item['page']}]\n"
            f"{item['text']}"
        )

    context = "\n\n".join(context_parts)

    user_prompt = f"""
የተጠቃሚው ጥያቄ፦
{question}

ከተጫነው ሰነድ የተገኙ ክፍሎች፦
{context}

ተግባር፦
ከላይ በቀረቡት የሰነድ ክፍሎች ብቻ ተነስተህ
የተጠቃሚውን ጥያቄ መልስ። ከጥያቄው ጋር የማይያያዝ
መረጃ አታቅርብ። መልሱ በሰነዱ ውስጥ ከሌለ
ይህን በግልጽ ግለጽ።
"""

    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": user_prompt}
    ]


# ============================================================
# SAFE PROMPT FITTING
# ============================================================

def prepare_model_inputs(tokenizer, question, retrieved_chunks):
    """
    Fit the prompt by removing the lowest-ranked retrieved passages first.
    Never slice the end of the complete chat prompt: that could remove
    the system instructions or the user's question.
    """
    working_chunks = [dict(item) for item in retrieved_chunks]

    while True:
        messages = build_messages(question, working_chunks)

        inputs = tokenizer.apply_chat_template(
            messages,
            add_generation_prompt=True,
            tokenize=True,
            return_dict=True,
            return_tensors="pt"
        )

        input_length = inputs["input_ids"].shape[1]

        if input_length <= MAX_INPUT_TOKENS:
            return inputs, working_chunks

        # The list is ranked best-to-worst, so remove the weakest passage.
        if len(working_chunks) > 1:
            working_chunks.pop()
            continue

        if len(working_chunks) == 1:
            # If even one passage is too long, shorten only that passage.
            passage_ids = tokenizer.encode(
                working_chunks[0]["text"],
                add_special_tokens=False
            )

            if len(passage_ids) > 80:
                shortened_ids = passage_ids[:int(len(passage_ids) * 0.75)]
                working_chunks[0]["text"] = tokenizer.decode(
                    shortened_ids,
                    skip_special_tokens=True
                )
                continue

            # Keep system instructions and question intact; omit context
            # rather than cutting off the chat template or the question.
            working_chunks = []
            continue

        # No context remains. The instructions and question should fit.
        messages = build_messages(question, [])
        inputs = tokenizer.apply_chat_template(
            messages,
            add_generation_prompt=True,
            tokenize=True,
            return_dict=True,
            return_tensors="pt"
        )

        if inputs["input_ids"].shape[1] > MAX_INPUT_TOKENS:
            raise ValueError(
                "The question and instructions exceed the model input limit. "
                "Please shorten the question."
            )

        return inputs, []


# ============================================================
# ANSWER GENERATION
# ============================================================

def generate_answer(question, retrieved_chunks):
    tokenizer, model = get_generator()

    inputs, used_chunks = prepare_model_inputs(
        tokenizer,
        question,
        retrieved_chunks
    )

    if "attention_mask" not in inputs:
        inputs["attention_mask"] = torch.ones_like(inputs["input_ids"])

    inputs = {
        key: value.to(DEVICE)
        for key, value in inputs.items()
    }

    with torch.inference_mode():
        outputs = model.generate(
            **inputs,
            max_new_tokens=MAX_NEW_TOKENS,
            do_sample=False,
            repetition_penalty=1.12,
            no_repeat_ngram_size=3,
            pad_token_id=tokenizer.pad_token_id,
            eos_token_id=tokenizer.eos_token_id
        )

    prompt_length = inputs["input_ids"].shape[1]
    generated_tokens = outputs[0, prompt_length:]

    answer = tokenizer.decode(
        generated_tokens,
        skip_special_tokens=True
    ).strip()

    return answer, used_chunks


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
    'Ask questions, request explanations, or summarize your uploaded '
    'Ethiopian legal documents.'
    '</div>',
    unsafe_allow_html=True
)

st.divider()


# ============================================================
# SIDEBAR: DOCUMENT UPLOAD AND PROCESSING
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
        st.caption(f"{len(uploaded_files)} PDF file(s) selected.")

    if process_button:
        file_hash = hashlib.sha256(
            b"".join(file.getvalue() for file in uploaded_files)
        ).hexdigest()

        with st.spinner("Extracting text and building the search index..."):
            try:
                chunks = process_documents(uploaded_files)

                if not chunks:
                    raise ValueError(
                        "No selectable text was found in the PDFs. "
                        "The files may be scanned images and require OCR."
                    )

                index, chunks = build_faiss_index(chunks)

                st.session_state.faiss_index = index
                st.session_state.chunks = chunks
                st.session_state.processed_hash = file_hash
                st.session_state.chat_history = []

                st.success(
                    f"Successfully indexed {len(chunks)} text chunks."
                )

            except Exception as exc:
                st.error(f"Document processing failed: {exc}")

    st.divider()

    if st.session_state.faiss_index is not None:
        st.success("Documents are ready.")

        st.metric(
            "Indexed text chunks",
            len(st.session_state.chunks)
        )

        if st.button("Clear Documents", width="stretch"):
            st.session_state.faiss_index = None
            st.session_state.chunks = []
            st.session_state.processed_hash = None
            st.session_state.chat_history = []

            gc.collect()
            st.rerun()


# ============================================================
# MAIN QUESTION-ANSWERING INTERFACE
# ============================================================

st.subheader("03 · Ask about your document")

if st.session_state.faiss_index is None:
    st.info(
        "Upload your legal PDF documents using the sidebar and click "
        "'Process Documents' before asking questions."
    )

else:
    question = st.text_area(
        "Your question",
        placeholder=(
            "ለምሳሌ፦ የመደመር ታላቁ ስትራቴጂ ምንድን ነው?"
        ),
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
                with st.spinner("Searching the uploaded documents..."):
                    retrieved = retrieve_documents(
                        question,
                        st.session_state.faiss_index,
                        st.session_state.chunks
                    )

                if not retrieved:
                    st.warning(
                        "No relevant passages were found in the uploaded "
                        "documents. Try rephrasing your question."
                    )

                elif retrieved[0]["similarity"] < MIN_SIMILARITY:
                    st.warning(
                        "The search results do not appear sufficiently "
                        "relevant to this question. Try using key terms "
                        "that appear in the document."
                    )

                    with st.expander("Inspect retrieved passages"):
                        for i, item in enumerate(retrieved, start=1):
                            st.markdown(
                                f"**Passage {i} — {item['source']}, "
                                f"page {item['page']}**"
                            )
                            st.write(item["text"])
                            st.caption(
                                f"Semantic similarity: {item['similarity']:.3f}"
                            )

                else:
                    with st.spinner("Generating an answer from the document..."):
                        answer, used_chunks = generate_answer(
                            question,
                            retrieved
                        )

                    if not answer:
                        st.warning(
                            "The model returned an empty answer. "
                            "Try a shorter or more specific question."
                        )

                    else:
                        st.markdown("### መልስ")

                        # Escape generated text before placing it in HTML.
                        # This keeps the answer readable and prevents model
                        # output from being interpreted as HTML.
                        safe_answer = html.escape(answer).replace("\n", "<br>")

                        st.markdown(
                            f'<div class="answer-box">{safe_answer}</div>',
                            unsafe_allow_html=True
                        )

                        st.session_state.chat_history.append({
                            "question": question,
                            "answer": answer
                        })

                        st.markdown("### 📚 Sources")

                        source_rows = []
                        for item in used_chunks:
                            source_rows.append({
                                "Document": item["source"],
                                "Page": item["page"],
                                "Semantic similarity": round(
                                    item["similarity"], 3
                                ),
                                "Lexical overlap": round(
                                    item["lexical_score"], 3
                                )
                            })

                        if source_rows:
                            st.dataframe(
                                source_rows,
                                width="stretch",
                                hide_index=True
                            )

                        with st.expander(
                            "View passages actually provided to the LLM"
                        ):
                            for i, item in enumerate(used_chunks, start=1):
                                st.markdown(
                                    f"**Passage {i}: {item['source']} "
                                    f"(Page {item['page']})**"
                                )
                                st.write(item["text"])
                                st.caption(
                                    f"Semantic similarity: "
                                    f"{item['similarity']:.3f} | "
                                    f"Combined score: "
                                    f"{item['combined_score']:.3f}"
                                )
                                st.divider()

                        if len(used_chunks) < len(retrieved):
                            st.info(
                                "Some retrieved passages were left out to "
                                "fit the model's input limit. The question "
                                "and system instructions were preserved."
                            )

            except Exception as exc:
                st.error(f"Answer generation failed: {exc}")
                st.exception(exc)


# ============================================================
# PREVIOUS QUESTIONS
# ============================================================

if st.session_state.chat_history:
    st.divider()

    with st.expander("Previous questions"):
        for item in reversed(st.session_state.chat_history):
            st.markdown(f"**ጥያቄ:** {item['question']}")
            st.markdown(f"**መልስ:** {item['answer']}")
            st.divider()


# ============================================================
# DISCLAIMER
# ============================================================

st.markdown(
    """
    <div class="disclaimer">
    This application provides document-based legal information for research
    and informational purposes only. It does not replace professional legal
    advice. Always verify answers against the original legal documents.
    </div>
    """,
    unsafe_allow_html=True
)
