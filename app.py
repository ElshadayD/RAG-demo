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
