"""
medibot.py  —  MediBot: RAG Medical Chatbot
--------------------------------------------
Nitin Tewari | Indiana University Bloomington
--------------------------------------------
"""

import streamlit as st
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from langchain.chains import RetrievalQA
from langchain_core.prompts import PromptTemplate
from langchain_huggingface import HuggingFaceEndpoint

# ── Import our custom spaCy module ────────────────────────────────────────────
from symptom_extractor import SymptomExtractor

# ── Page config ───────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="MediBot 🩺",
    page_icon="🩺",
    layout="wide",
)

# ── Constants ─────────────────────────────────────────────────────────────────
DB_FAISS_PATH   = "vectorstore/db_faiss"
HUGGINGFACE_REPO_ID = "mistralai/Mistral-7B-Instruct-v0.3"

CUSTOM_PROMPT_TEMPLATE = """
You are MediBot, a helpful and empathetic medical assistant.
Use the context below to answer the user's question accurately.
If you are unsure, say "I don't know" — do not make up answers.

Detected symptoms from the user's query: {symptoms}

Context:
{context}

User Question: {question}

Answer:
"""

# ── Cached loaders ────────────────────────────────────────────────────────────

@st.cache_resource
def load_symptom_extractor():
    return SymptomExtractor()

@st.cache_resource
def load_vectorstore():
    embeddings = HuggingFaceEmbeddings(
        model_name="sentence-transformers/all-MiniLM-L6-v2"
    )
    return FAISS.load_local(
        DB_FAISS_PATH, embeddings, allow_dangerous_deserialization=True
    )

@st.cache_resource
def load_llm():
    return HuggingFaceEndpoint(
        repo_id=HUGGINGFACE_REPO_ID,
        temperature=0.5,
        max_new_tokens=512,
    )

def build_qa_chain(llm, vectorstore, symptom_summary: str):
    """Build a RetrievalQA chain with symptom-aware prompt."""
    prompt = PromptTemplate(
        template=CUSTOM_PROMPT_TEMPLATE,
        input_variables=["context", "question", "symptoms"],
    )
    # Partial-fill the symptoms variable
    prompt_with_symptoms = prompt.partial(symptoms=symptom_summary)

    return RetrievalQA.from_chain_type(
        llm=llm,
        chain_type="stuff",
        retriever=vectorstore.as_retriever(search_kwargs={"k": 3}),
        return_source_documents=True,
        chain_type_kwargs={"prompt": prompt_with_symptoms},
    )

# ── UI ─────────────────────────────────────────────────────────────────────────

def main():
    # ── Sidebar ───────────────────────────────────────────────────────────────
    with st.sidebar:
        st.image("https://img.icons8.com/color/96/caduceus.png", width=80)
        st.title("MediBot 🩺")
        st.markdown(
            "An AI-powered medical chatbot using **RAG** (Retrieval-Augmented Generation) "
            "with **spaCy NER** for symptom understanding."
        )
        st.divider()

        # Symptom panel — populated after each query
        symptom_panel = st.empty()
        symptom_panel.info("Ask a question to see detected symptoms here.")

        st.divider()
        st.caption("Built by Nitin Tewari · IU Bloomington · 2025")
        st.caption("Stack: HuggingFace · FAISS · Mistral · spaCy · Streamlit")

    # ── Main panel ────────────────────────────────────────────────────────────
    st.title("MediBot — Medical Q&A Assistant 🩺")
    st.markdown(
        "Ask me about symptoms, conditions, or medications. "
        "I'll extract your symptoms automatically and find the most relevant answers."
    )

    # Load resources
    with st.spinner("Loading models..."):
        extractor   = load_symptom_extractor()
        vectorstore = load_vectorstore()
        llm         = load_llm()

    # ── Conversation history ───────────────────────────────────────────────────
    if "messages" not in st.session_state:
        st.session_state.messages = []

    # Render past messages
    for msg in st.session_state.messages:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])
            if msg["role"] == "assistant" and "sources" in msg:
                with st.expander("📚 Source Documents"):
                    for doc in msg["sources"]:
                        st.caption(doc.page_content[:300] + "...")

    # ── Chat input ─────────────────────────────────────────────────────────────
    if user_input := st.chat_input("Describe your symptoms or ask a medical question..."):

        # Show user message
        with st.chat_message("user"):
            st.markdown(user_input)
        st.session_state.messages.append({"role": "user", "content": user_input})

        # ── spaCy extraction ──────────────────────────────────────────────────
        enriched_query, metadata = extractor.enrich_query(user_input)
        symptom_summary = (
            ", ".join([s["symptom"] for s in metadata["symptoms"]])
            if metadata["symptoms"] else "None detected"
        )

        # Update sidebar symptom panel
        with symptom_panel:
            st.markdown(extractor.format_for_display(metadata))

        # ── RAG retrieval + LLM ───────────────────────────────────────────────
        with st.chat_message("assistant"):
            with st.spinner("Searching medical knowledge base..."):
                qa_chain = build_qa_chain(llm, vectorstore, symptom_summary)
                response = qa_chain.invoke({"query": enriched_query})

            answer       = response["result"]
            source_docs  = response.get("source_documents", [])

            st.markdown(answer)

            # Show source documents
            if source_docs:
                with st.expander("📚 Source Documents"):
                    for doc in source_docs:
                        st.caption(doc.page_content[:300] + "...")

            # Show enriched query (collapsible, for transparency)
            with st.expander("🔍 Query enriched by spaCy"):
                st.code(enriched_query, language="text")

        # Save assistant message to history
        st.session_state.messages.append({
            "role":    "assistant",
            "content": answer,
            "sources": source_docs,
        })


if __name__ == "__main__":
    main()
