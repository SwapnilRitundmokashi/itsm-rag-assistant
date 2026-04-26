import streamlit as st
from dotenv import load_dotenv
from src.chain import get_rag_chain

load_dotenv()

st.set_page_config(page_title="ITSM RAG Assistant", page_icon="🛠️", layout="wide")
st.title("🛠️ ITSM RAG Assistant")
st.caption("Ask questions about IT infrastructure, ITIL processes, and ticket handling.")

if "chain" not in st.session_state:
    with st.spinner("Loading RAG chain..."):
        st.session_state.chain = get_rag_chain()

if "messages" not in st.session_state:
    st.session_state.messages = []

for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])
        if "sources" in msg:
            with st.expander("📄 Sources"):
                for src in msg["sources"]:
                    st.caption(f"`{src}`")

if prompt := st.chat_input("Ask an IT question..."):
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    with st.chat_message("assistant"):
        with st.spinner("Retrieving & generating..."):
            result = st.session_state.chain.invoke({"query": prompt})
            answer = result["result"]
            sources = [doc.metadata.get("source", "unknown") for doc in result["source_documents"]]
            st.markdown(answer)
            with st.expander("📄 Sources"):
                for src in set(sources):
                    st.caption(f"`{src}`")
        st.session_state.messages.append({
            "role": "assistant", "content": answer, "sources": list(set(sources))
        })