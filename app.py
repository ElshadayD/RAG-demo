"""Usage: python upgrade_app.py your_app.py  (writes legal_assistant.py, original untouched)"""
import sys
s=open(sys.argv[1],encoding="utf-8-sig").read()

def between(a,b,new):
    global s
    i=s.index(a); j=s.index(b,i); s=s[:i]+new+s[j:]
def sub(a,b):
    global s
    assert a in s,a; s=s.replace(a,b,1)

sub("CHUNK_WORDS = 170","CHUNK_WORDS = 100"); sub("CHUNK_OVERLAP = 30","CHUNK_OVERLAP = 20")

# ---------- style ----------
between('st.markdown(\n    """\n    <style>', '# ============================================================\n# MODEL LOADING', '''st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Noto+Sans+Ethiopic:wght@400;500;700&family=Noto+Serif+Ethiopic:wght@600;700&display=swap');
.stApp{background:#f6f7f4;color:#1f2a27}
.block-container{max-width:920px;padding-top:3rem}
.stApp p,.stApp li,.stApp label,.stApp textarea,.stApp button{font-family:'Noto Sans Ethiopic',sans-serif}
h1,h2,h3{font-family:'Noto Serif Ethiopic',serif!important;color:#14352c!important}
p,li,label{color:#35433f}
.hero{background:#14352c;border-bottom:4px solid #b8933f;border-radius:14px;padding:28px 32px;margin-bottom:22px}
.hero .t{font:700 28px/1.4 'Noto Serif Ethiopic',serif;color:#fff}
.hero .s{color:#cfdcd6;margin-top:6px;font-size:14px}
section[data-testid="stSidebar"]{background:#eaeee8;border-right:1px solid #d8ded6}
.stButton button,.stFormSubmitButton button,.stDownloadButton button{border-radius:8px;border:1px solid #14352c;min-height:42px;background:#fff}
.stButton button p,.stDownloadButton button p{color:#14352c}
button[kind^="primary"]{background:#14352c!important}
button[kind^="primary"] p{color:#fff!important}
textarea{background:#fff!important;color:#1f2a27!important;line-height:1.7!important}
[data-testid="stForm"],[data-testid="stExpander"]{background:#fff;border:1px solid #dde2dc;border-radius:12px}
.st-key-answer{background:#fff;border:1px solid #dde2dc;border-left:5px solid #b8933f;border-radius:12px;padding:24px 30px}
.st-key-answer p,.st-key-answer li{font-size:16px;line-height:2;color:#1f2a27}
.doc{background:#fff;border:1px solid #d8ded6;border-radius:8px;padding:10px 12px;margin-bottom:8px;font-size:13px;overflow-wrap:anywhere}
.doc span{display:block;color:#6b7a75;font-size:12px}
.app-footer{text-align:center;color:#6b7a75;font-size:12px;margin-top:36px}
</style>
""", unsafe_allow_html=True)


''')

# ---------- context, prompt, generation ----------
between('def build_context(results, tokenizer):', '# ============================================================\n# SESSION STATE', '''def build_messages(question, context):

    # Short instructions work better than long rule lists on a 400M model,
    # and they leave more room for the document text.
    if re.search(r"[\\u1200-\\u137F]", question):
        system = (
            "አንተ የሕግ ሰነድ ረዳት ነህ። ከታች በቀረበው ጽሑፍ ላይ ብቻ ተመስርተህ "
            "ግልጽና አጭር መልስ በአማርኛ ስጥ። መረጃው ከሌለ እንደሌለ ተናገር።"
        )
        user = f"ጽሑፍ፦\\n{context}\\n\\nጥያቄ፦ {question}"
    else:
        system = (
            "You are a legal document assistant. Answer clearly and briefly "
            "using only the text provided. If it does not contain the answer, "
            "say so."
        )
        user = f"Text:\\n{context}\\n\\nQuestion: {question}"

    return [
        {"role": "system", "content": system},
        {"role": "user", "content": user},
    ]


def count_prompt_tokens(question, context, tokenizer):

    return len(tokenizer.apply_chat_template(
        build_messages(question, context),
        add_generation_prompt=True,
        tokenize=True,
        return_dict=True,
    )["input_ids"])


def build_context(question, results, tokenizer):

    # Fit the excerpts into the space actually left, so the instructions
    # and question are never cut off.
    remaining = min(
        MAX_CONTEXT_TOKENS,
        MAX_INPUT_TOKENS - count_prompt_tokens(question, "", tokenizer) - 16,
    )

    parts, used = [], []

    for result in results:

        if remaining < 40:
            break

        tokens = tokenizer.encode(
            result["text"], add_special_tokens=False
        )[:remaining]

        parts.append(
            tokenizer.decode(tokens, skip_special_tokens=True)
            .rstrip("\\ufffd")
        )
        used.append(result)
        remaining -= len(tokens) + 2

    return "\\n\\n".join(parts), used


def polish_answer(text, hit_limit=False):

    text = unicodedata.normalize("NFC", text)
    text = re.sub(r"<\\|[^>]*\\|>", "", text).replace("\\ufffd", "").strip()

    # Put list items on their own lines.
    text = re.sub(r"(?<=[።፦:?!.])[ \\t]+(?=(?:\\d{1,2}[.)]|[•*])[ \\t]+\\D)", "\\n", text)
    text = re.sub(r"(?m)^[•*]\\s*", "- ", text)

    # Drop repeated sentences while keeping line breaks.
    seen, lines = set(), []

    for line in text.split("\\n"):
        kept = []
        for sentence in re.split(r"(?<=[።?!])\\s*|(?<=\\D\\.)\\s+", line.strip()):
            key = re.sub(r"\\W", "", sentence).lower()
            if sentence and key not in seen:
                kept.append(sentence)
                seen.add(key)
        if kept:
            lines.append(" ".join(kept))

    text = "\\n".join(lines)

    # If generation ran out of room, remove the unfinished last sentence.
    if hit_limit:
        ends = [m.end() for m in re.finditer(r"[።?!]|(?<=\\D)\\.(?=\\s|$)", text)]
        if ends:
            text = text[:ends[-1]]

    # Blank lines between paragraphs, but keep lists compact.
    return re.sub(r"\\n(?!- |\\d{1,2}[.)])", "\\n\\n", text).strip()


# ============================================================
# GENERATE ANSWER
# ============================================================

@torch.inference_mode()
def generate_answer(question, context, model, tokenizer):

    inputs = tokenizer.apply_chat_template(
        build_messages(question, context),
        add_generation_prompt=True,
        tokenize=True,
        return_dict=True,
        return_tensors="pt",
    )

    length = inputs["input_ids"].shape[1]

    if length > MAX_INPUT_TOKENS:
        raise ValueError("Your question is too long. Please shorten it.")

    stop_ids = {tokenizer.eos_token_id}
    eot = tokenizer.convert_tokens_to_ids("<|eot_id|>")

    if eot is not None and eot != tokenizer.unk_token_id:
        stop_ids.add(eot)

    stop_ids.discard(None)

    output = model.generate(
        **inputs,
        max_new_tokens=MAX_NEW_TOKENS,
        do_sample=False,
        repetition_penalty=1.15,
        # A size of 3 can block normal Amharic word endings and legal phrases.
        no_repeat_ngram_size=6,
        eos_token_id=list(stop_ids),
        pad_token_id=(
            tokenizer.pad_token_id
            if tokenizer.pad_token_id is not None
            else tokenizer.eos_token_id
        ),
        use_cache=True,
    )

    new_ids = output[0, length:]

    return polish_answer(
        tokenizer.decode(new_ids, skip_special_tokens=True),
        hit_limit=(
            len(new_ids) >= MAX_NEW_TOKENS
            and int(new_ids[-1]) not in stop_ids
        ),
    )


''')

# ---------- header, sidebar ----------
between('st.markdown(\n    """\n    <div class="app-header">', '# ============================================================\n# SIDEBAR', '''st.markdown(
    '<div class="hero"><div class="t">⚖️ የሕግ ሰነድ ረዳት</div>'
    '<div class="s">Amharic Legal Document Assistant. Ask about your '
    'Ethiopian legal documents in Amharic or English.</div></div>',
    unsafe_allow_html=True,
)


''')
between('            st.markdown(\n                f"""\n                <div class="document-card">', '        st.caption(\n            f"{len', '''            st.markdown(
                f'<div class="doc">📄 {html.escape(document["filename"])}'
                f'<span>{document["pages"]} pages, '
                f'{document["chunks"]} passages</span></div>',
                unsafe_allow_html=True,
            )

''')

# ---------- main area ----------
between('    st.markdown("### Document Question Answering")', 'else:\n\n    # ----', '''    st.markdown("### Start with your documents")

    st.markdown(
        "1. Upload one or more PDF files in the sidebar.\\n"
        "2. Select **Process Documents**.\\n"
        "3. Ask a question in Amharic or English."
    )

''')
between('    # LIBRARY OVERVIEW', '    # --------------------------------------------------------\n    # QUESTION INTERFACE', '''
''')
sub('''                    context = build_context(
                        results,
                        tokenizer,
                    )''','''                    context, results = build_context(
                        question,
                        results,
                        tokenizer,
                    )''')

between('    # DISPLAY LATEST ANSWER', '# ============================================================\n# FOOTER', '''    # DISPLAY LATEST ANSWER
    # --------------------------------------------------------

    if st.session_state.history:

        latest = st.session_state.history[-1]

        source_list = list(dict.fromkeys(
            f"{r['filename']}, page {r['page']}"
            for r in latest["sources"]
        ))

        answer_tab, source_tab, history_tab = st.tabs(
            ["Answer", "Sources", "Earlier questions"]
        )

        with answer_tab:

            with st.container(key="answer"):
                st.caption(latest["question"])
                st.markdown(latest["answer"])
                st.caption("Based on: " + "; ".join(source_list))

            st.caption(
                "AI-generated. Check important points against "
                "the original legislation."
            )

            st.download_button(
                "Download answer",
                data=(
                    f"Question:\\n{latest['question']}\\n\\n"
                    f"Answer:\\n{latest['answer']}\\n\\n"
                    "Sources:\\n- " + "\\n- ".join(source_list) + "\\n"
                ),
                file_name="legal_answer.txt",
                mime="text/plain",
            )

        with source_tab:

            for i, result in enumerate(latest["sources"], 1):
                with st.expander(
                    f"{result['filename']}, page {result['page']}",
                    expanded=(i == 1),
                ):
                    st.write(result["text"])
                    st.caption(f"Match score: {result['score']:.3f}")

        with history_tab:

            if len(st.session_state.history) == 1:
                st.caption("Your earlier questions will appear here.")

            for item in reversed(st.session_state.history[:-1]):
                with st.expander(item["question"]):
                    st.markdown(item["answer"])


''')
compile(s,"legal_assistant.py","exec")
open("legal_assistant.py","w",encoding="utf-8").write(s)
print("Created legal_assistant.py")
