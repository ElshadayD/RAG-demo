import html
import re
import unicodedata

import numpy as np
import pymupdf
import sentencepiece as spm
import streamlit as st
import torch
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from huggingface_hub import hf_hub_download
from transformers import (AutoModelForCausalLM, LogitsProcessor,
                          LogitsProcessorList, NoRepeatNGramLogitsProcessor,
                          RepetitionPenaltyLogitsProcessor)

st.set_page_config(page_title="Amharic Legal Assistant", page_icon="⚖️",
                   layout="wide", initial_sidebar_state="expanded")

MODEL_REPO = "fidelizML/AmhariXLM-0.5B-v2"
N_THREADS = 2
MAX_NEW_TOKENS = 250  # includes the model's <think> reasoning
MAX_INPUT_TOKENS = 768 - MAX_NEW_TOKENS
CHUNK_WORDS = 100
CHUNK_OVERLAP = 20
TOP_K = 4
MAX_CONTEXT_TOKENS = 450
MIN_SCORE = 0.05  # raise if unrelated passages still get through

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Noto+Sans+Ethiopic:wght@400;500;700&family=Noto+Serif+Ethiopic:wght@700&display=swap');
.stApp{background:#f6f7f4;color:#1f2a27}
.block-container{max-width:920px;padding-top:3rem}
.stApp p,.stApp li,.stApp label,.stApp textarea{font-family:'Noto Sans Ethiopic',sans-serif}
.stApp h1,.stApp h2,.stApp h3{font-family:'Noto Serif Ethiopic',serif;color:#14352c}
.stApp p,.stApp li,.stApp label{color:#35433f}
.hero{background:#14352c;border-bottom:4px solid #b8933f;border-radius:14px;padding:28px 32px;margin-bottom:22px}
.hero .t{font:700 28px/1.4 'Noto Serif Ethiopic',serif;color:#fff}
.hero .s{color:#cfdcd6;margin-top:6px;font-size:14px}
section[data-testid="stSidebar"]{background:#eaeee8;border-right:1px solid #d8ded6}
.stApp button{border-radius:8px;border-color:#14352c;background:#fff}
.stApp button p{color:#14352c}
.stApp button[kind^="primary"]{background:#14352c}
.stApp button[kind^="primary"] p{color:#fff}
.stApp textarea{background:#fff;color:#1f2a27;line-height:1.7}
[data-testid="stForm"],[data-testid="stExpander"]{background:#fff;border:1px solid #dde2dc;border-radius:12px}
.st-key-answer{background:#fff;border:1px solid #dde2dc;border-left:5px solid #b8933f;border-radius:12px;padding:24px 30px}
.st-key-answer p,.st-key-answer li{font-size:16px;line-height:2;color:#1f2a27}
.doc{background:#fff;border:1px solid #d8ded6;border-radius:8px;padding:10px 12px;margin-bottom:8px;font-size:13px;overflow-wrap:anywhere}
.doc span{display:block;color:#6b7a75;font-size:12px}
</style>
""", unsafe_allow_html=True)


@st.cache_resource(show_spinner="Loading Amharic language model...")
def get_model():
    torch.set_num_threads(N_THREADS)
    tokenizer = spm.SentencePieceProcessor(
        model_file=hf_hub_download(MODEL_REPO, "tokenizer.model"))
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_REPO, torch_dtype=torch.float32, low_cpu_mem_usage=True)
    model.to("cpu")
    model.eval()
    return model, tokenizer


def normalize_text(text):
    text = unicodedata.normalize("NFC", str(text or "")).replace("\x00", " ")
    # Old Ethiopic punctuation: "፡፡" is a full stop, "፡" separates words.
    text = text.replace("፡፡", "። ").replace("፡-", "፦").replace("፡", " ")
    return re.sub(r"\s+", " ", text).strip()


def process_pdf(pdf_bytes, filename):
    chunks, page_count = [], 0
    with pymupdf.open(stream=pdf_bytes, filetype="pdf") as document:
        for number, page in enumerate(document, 1):
            # Word-level extraction splits words by their position on the page.
            raw = " ".join(w[4] for w in page.get_text("words"))
            words = normalize_text(raw).split()
            if not words:
                continue
            page_count += 1
            for start in range(0, len(words), CHUNK_WORDS - CHUNK_OVERLAP):
                text = " ".join(words[start:start + CHUNK_WORDS])
                if len(text) > 20:
                    chunks.append({"text": text, "filename": filename, "page": number})
                if start + CHUNK_WORDS >= len(words):
                    break
    return chunks, page_count


def retrieve(question):
    scores = cosine_similarity(
        st.session_state.vectorizer.transform([normalize_text(question)]),
        st.session_state.matrix).flatten()
    return [{**st.session_state.chunks[i], "score": float(scores[i])}
            for i in np.argsort(scores)[::-1][:TOP_K] if scores[i] >= MIN_SCORE]


def split_sentences(text):
    return [s.strip() for s in re.split(r"(?<=[።?!])\s*|(?<=\D\.)\s+", text)
            if s.strip()]


def prepare_text(text):
    # The model expects numbers as paired tokens: 2344 -> <N23><N44>.
    def split(match):
        n = match.group(0)
        first = len(n) % 2 or 2
        parts = [n[:first]] + [n[i:i + 2] for i in range(first, len(n), 2)]
        return "".join(f"<N{p}>" for p in parts)
    return re.sub(r"(?<!\d)\d+", split, text)


def key_sentences(question, results, limit=4):
    # Exact sentences from the documents that best match the question.
    sentences = list(dict.fromkeys(
        s for r in results for s in split_sentences(r["text"]) if len(s) > 25))
    if not sentences:
        return []
    vectorizer = st.session_state.vectorizer
    scores = cosine_similarity(
        vectorizer.transform([normalize_text(question)]),
        vectorizer.transform(sentences)).flatten()
    best = sorted(i for i in np.argsort(scores)[::-1][:limit] if scores[i] > 0)
    return [sentences[i] for i in best]


def encode_prompt(question, context, tokenizer):
    # Completion format from the model card: no chat markers, no BOS.
    prompt = f"{context}\n{question.strip()}\n" if context else f"{question.strip()}\n"
    return tokenizer.encode(prepare_text(prompt), out_type=int)


def build_context(question, sentences, tokenizer):
    used_by_prompt = len(encode_prompt(question, "", tokenizer))
    remaining = min(MAX_CONTEXT_TOKENS, MAX_INPUT_TOKENS - used_by_prompt - 32)
    parts = []
    for sentence in sentences:
        size = len(tokenizer.encode(prepare_text(sentence), out_type=int))
        if size > remaining:
            break
        parts.append(sentence)
        remaining -= size + 1
    return " ".join(parts)


def remove_repeats(text):
    # Glued repeats inside a word: "አገዳአገዳ" -> "አገዳ".
    text = re.sub(r"([\u1200-\u135A]{3,}?)\1+", r"\1", text)
    # A word or short phrase (up to 6 words) repeated back to back.
    return re.sub(r"(?<!\S)([^\s\d]+(?:[ \t]+[^\s\d]+){0,5}?)(?:[ \t]+\1)+(?![^\s።፣፤.?!])",
                  r"\1", text)


def polish_answer(text, hit_limit):
    text = unicodedata.normalize("NFC", text)
    text = re.sub(r"<\|[^>]*\|>", "", text).replace("\ufffd", "").strip()
    # Add the missing space after Amharic punctuation.
    text = re.sub(r"([።፣፤፥፦?!])(?=[\u1200-\u135A])", r"\1 ", text)
    text = remove_repeats(text)
    # Put list items on their own lines.
    text = re.sub(r"(?<=[።፦:?!.])[ \t]+(?=(?:\d{1,2}[.)]|[•*])[ \t]+\D)", "\n", text)
    text = re.sub(r"(?m)^[•*]\s+", "- ", text)
    # Drop repeated sentences.
    seen, lines = set(), []
    for line in text.split("\n"):
        kept = []
        for sentence in split_sentences(line):
            key = re.sub(r"\W", "", sentence).lower()
            if key not in seen:
                kept.append(sentence)
                seen.add(key)
        if kept:
            lines.append(" ".join(kept))
    text = "\n".join(lines)
    # Remove an unfinished last sentence.
    if hit_limit:
        ends = [m.end() for m in re.finditer(r"[።?!]|(?<=\D)\.(?=\s|$)", text)]
        if ends:
            text = text[:ends[-1]]
    return re.sub(r"\n(?!- |\d{1,2}[.)])", "\n\n", text).strip()


class GeneratedOnly(LogitsProcessor):
    """Apply a repetition rule to the answer only, not to the prompt."""

    def __init__(self, prompt_length, processor):
        self.prompt_length = prompt_length
        self.processor = processor

    def __call__(self, input_ids, scores):
        if input_ids.shape[1] <= self.prompt_length:
            return scores
        return self.processor(input_ids[:, self.prompt_length:], scores)


@torch.inference_mode()
def generate_answer(question, context, model, tokenizer):
    prompt_ids = encode_prompt(question, context, tokenizer)
    length = len(prompt_ids)
    if length > MAX_INPUT_TOKENS:
        raise ValueError("Your question is too long. Please shorten it.")
    input_ids = torch.tensor([prompt_ids])
    output = model.generate(
        input_ids=input_ids, attention_mask=torch.ones_like(input_ids),
        max_new_tokens=MAX_NEW_TOKENS, do_sample=False,
        repetition_penalty=1.0,  # replaced by the processors below
        logits_processor=LogitsProcessorList([
            GeneratedOnly(length, RepetitionPenaltyLogitsProcessor(1.1)),
            GeneratedOnly(length, NoRepeatNGramLogitsProcessor(8)),
        ]),
        eos_token_id=model.config.eos_token_id,
        pad_token_id=model.config.pad_token_id,
        use_cache=True)
    new_ids = output[0, length:].tolist()
    hit_limit = (len(new_ids) >= MAX_NEW_TOKENS
                 and new_ids[-1] != model.config.eos_token_id)
    text = re.sub(r"<N(\d{1,2})>", r"\1", tokenizer.decode(new_ids))
    # Hide the reasoning block, including one that was cut off.
    text = re.sub(r"<think>.*?(?:</think>|$)", "", text, flags=re.S)
    return polish_answer(text, hit_limit)


def empty_library():
    return {"chunks": [], "vectorizer": None, "matrix": None,
            "documents": [], "history": []}


for key, value in empty_library().items():
    st.session_state.setdefault(key, value)

st.markdown(
    '<div class="hero"><div class="t">⚖️ የሕግ ሰነድ ረዳት</div>'
    '<div class="s">Amharic Legal Document Assistant. Ask about your Ethiopian '
    'legal documents in Amharic or English.</div></div>', unsafe_allow_html=True)

with st.sidebar:
    st.markdown("## Document library")
    files = st.file_uploader("Upload PDF files", type=["pdf"], accept_multiple_files=True)

    if st.button("Process documents", type="primary", use_container_width=True):
        if not files:
            st.warning("Upload at least one PDF document.")
        else:
            chunks, documents = [], []
            with st.spinner("Reading documents..."):
                for file in files:
                    try:
                        new_chunks, pages = process_pdf(file.getvalue(), file.name)
                        chunks.extend(new_chunks)
                        documents.append({"filename": file.name, "pages": pages,
                                          "chunks": len(new_chunks)})
                    except Exception as e:
                        st.error(f"Could not process {file.name}: {e}")
            if chunks:
                vectorizer = TfidfVectorizer(
                    analyzer="char_wb", ngram_range=(2, 5),
                    sublinear_tf=True, max_features=150000)
                matrix = vectorizer.fit_transform([c["text"] for c in chunks])
                st.session_state.update(
                    chunks=chunks, vectorizer=vectorizer, matrix=matrix,
                    documents=documents, history=[])
                st.success("Document library is ready.")
            else:
                st.error("No readable text was found. Scanned PDFs need OCR first.")

    for document in st.session_state.documents:
        st.markdown(
            f'<div class="doc">📄 {html.escape(document["filename"])}'
            f'<span>{document["pages"]} pages, {document["chunks"]} passages</span></div>',
            unsafe_allow_html=True)

    if st.button("Clear library", use_container_width=True):
        st.session_state.update(empty_library())
        st.rerun()

    st.caption("Model: AmhariXLM 0.5B v2")

if not st.session_state.chunks:
    st.markdown("### Start with your documents")
    st.markdown("1. Upload one or more PDF files in the sidebar.\n"
                "2. Select **Process documents**.\n"
                "3. Ask a question in Amharic or English.")
else:
    with st.form("question_form"):
        question = st.text_area("Your question", height=115,
                                placeholder="የሥራ ውል ሕጋዊ መስፈርቶች ምንድናቸው?")
        asked = st.form_submit_button("Generate answer", type="primary",
                                      use_container_width=True)

    if asked:
        if not question.strip():
            st.warning("Enter a question first.")
        else:
            try:
                results = retrieve(question)
                if not results:
                    st.warning("No relevant passages found. Try rephrasing your question.")
                else:
                    model, tokenizer = get_model()
                    excerpts = key_sentences(question, results)
                    # Give the small model only the best-matching sentences.
                    context = build_context(
                        question, excerpts or [results[0]["text"]], tokenizer)
                    with st.spinner("Preparing your answer..."):
                        answer = generate_answer(question, context, model, tokenizer)
                    if answer:
                        st.session_state.history.append(
                            {"question": question, "answer": answer, "sources": results,
                             "excerpts": excerpts})
                    else:
                        st.warning("The model returned an empty answer. Try rephrasing.")
            except Exception as e:
                st.error(f"Could not generate an answer: {e}")

    if st.session_state.history:
        latest = st.session_state.history[-1]
        sources = "; ".join(dict.fromkeys(
            f"{r['filename']}, page {r['page']}" for r in latest["sources"]))
        answer_tab, source_tab, history_tab = st.tabs(
            ["Answer", "Sources", "Earlier questions"])

        with answer_tab:
            with st.container(key="answer"):
                st.caption(latest["question"])
                st.markdown("**AI answer (may be inaccurate)**")
                st.markdown(latest["answer"])
                st.markdown("**From your documents**")
                for sentence in latest["excerpts"]:
                    st.markdown(f"> {sentence}")
                st.caption(f"Based on: {sources}")
            st.caption("AI-generated. Check important points against the original legislation.")
            st.download_button(
                "Download answer", file_name="legal_answer.txt", mime="text/plain",
                data=f"Question:\n{latest['question']}\n\nAnswer:\n{latest['answer']}"
                     f"\n\nSources:\n{sources}\n")

        with source_tab:
            for i, result in enumerate(latest["sources"]):
                with st.expander(f"{result['filename']}, page {result['page']}",
                                 expanded=i == 0):
                    st.write(result["text"])

        with history_tab:
            if len(st.session_state.history) == 1:
                st.caption("Your earlier questions will appear here.")
            for item in reversed(st.session_state.history[:-1]):
                with st.expander(item["question"]):
                    st.markdown(item["answer"])
