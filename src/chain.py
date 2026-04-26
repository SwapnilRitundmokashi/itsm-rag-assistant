"""RAG chain using modern LCEL (LangChain Expression Language)."""
from langchain_chroma import Chroma
from langchain_community.embeddings.fastembed import FastEmbedEmbeddings
from langchain_groq import ChatGroq
from langchain_core.prompts import PromptTemplate
from langchain_core.runnables import RunnablePassthrough, RunnableLambda
from langchain_core.output_parsers import StrOutputParser
import os

PROMPT = PromptTemplate.from_template(
    """You are an IT Support assistant. Answer the user's question using ONLY the context below.
If the answer isn't in the context, say "I don't have that information in the knowledge base."
Be concise and specific.

Context:
{context}

Question: {question}

Answer:"""
)


def _format_docs(docs):
    return "\n\n".join(doc.page_content for doc in docs)


class RAGChain:
    """LCEL-based RAG chain that returns answer + source documents."""

    def __init__(self):
        embeddings = FastEmbedEmbeddings(model_name="BAAI/bge-small-en-v1.5")
        self.db = Chroma(persist_directory="chroma_db", embedding_function=embeddings)
        self.retriever = self.db.as_retriever(search_kwargs={"k": 4})

        self.llm = ChatGroq(
            model="llama-3.3-70b-versatile",
            temperature=0.1,
            api_key=os.getenv("GROQ_API_KEY"),
        )

        # The LCEL chain: question -> retrieve -> format -> prompt -> llm -> string
        self.chain = (
            {
                "context": self.retriever | RunnableLambda(_format_docs),
                "question": RunnablePassthrough(),
            }
            | PROMPT
            | self.llm
            | StrOutputParser()
        )

    def invoke(self, input_dict: dict) -> dict:
        """Mimics the old RetrievalQA interface for compatibility with app.py."""
        question = input_dict["query"]
        docs = self.retriever.invoke(question)
        answer = self.chain.invoke(question)
        return {
            "result": answer,
            "source_documents": docs,
        }


def get_rag_chain() -> RAGChain:
    return RAGChain()