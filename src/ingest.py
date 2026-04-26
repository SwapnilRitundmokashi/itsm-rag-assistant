"""Ingest IT topics from Wikipedia into ChromaDB - final version."""
import wikipedia
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_chroma import Chroma
from langchain_community.embeddings.fastembed import FastEmbedEmbeddings

DB_DIR = "chroma_db"
BATCH_SIZE = 16  # small for low-RAM Windows machines

TOPICS = [
    "ITIL",
    "IT service management",
    "Incident management (ITSM)",
    "Change management (ITSM)",
    "Problem management",
    "ServiceNow",
    "Active Directory",
    "Virtual private network",
    "Windows Server",
    "VMware vSphere",
    "Veeam",
    "SolarWinds",
    "Backup",
    "Disaster recovery",
    "Network security",
    "Firewall (computing)",
    "Domain Name System",
    "Dynamic Host Configuration Protocol",
    "Internet protocol suite",
    "Network switch",
    "Router (computing)",
    "Computer network",
]


def fetch_page(topic: str):
    """Fetch a Wikipedia page robustly. auto_suggest=False fixes the 'ITIL -> iti' bug."""
    try:
        page = wikipedia.page(topic, auto_suggest=False, redirect=True)
        return Document(
            page_content=page.content,
            metadata={"source": page.url, "title": page.title},
        )
    except wikipedia.exceptions.DisambiguationError as e:
        try:
            page = wikipedia.page(e.options[0], auto_suggest=False)
            return Document(
                page_content=page.content,
                metadata={"source": page.url, "title": page.title},
            )
        except Exception as ex:
            print(f"        FAILED disambiguation ({type(ex).__name__})", flush=True)
            return None
    except wikipedia.exceptions.PageError:
        try:
            results = wikipedia.search(topic, results=1)
            if results:
                page = wikipedia.page(results[0], auto_suggest=False)
                print(f"        (matched via search -> {page.title})", flush=True)
                return Document(
                    page_content=page.content,
                    metadata={"source": page.url, "title": page.title},
                )
        except Exception as ex:
            print(f"        FAILED search ({type(ex).__name__})", flush=True)
        return None
    except Exception as e:
        print(f"        FAILED ({type(e).__name__}: {str(e)[:80]})", flush=True)
        return None


def build_vector_store():
    print(f"[1/4] Loading {len(TOPICS)} topics from Wikipedia...\n", flush=True)
    all_docs = []
    for topic in TOPICS:
        print(f"  -> {topic}", flush=True)
        doc = fetch_page(topic)
        if doc:
            all_docs.append(doc)
            print(f"        OK  ({len(doc.page_content):,} chars)", flush=True)

    print(f"\n      Loaded {len(all_docs)} / {len(TOPICS)} documents\n", flush=True)

    if not all_docs:
        print("ERROR: No documents loaded. Aborting.", flush=True)
        return None

    print("[2/4] Splitting into chunks...", flush=True)
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=800,
        chunk_overlap=100,
        separators=["\n\n", "\n", ". ", " "],
    )
    chunks = splitter.split_documents(all_docs)
    print(f"      Created {len(chunks)} chunks\n", flush=True)

    print("[3/4] Loading FastEmbed model...", flush=True)
    embeddings = FastEmbedEmbeddings(model_name="BAAI/bge-small-en-v1.5")

    print(f"\n[4/4] Building ChromaDB vector store (batch size {BATCH_SIZE})...", flush=True)

    # Create empty Chroma DB first
    db = Chroma(
        embedding_function=embeddings,
        persist_directory=DB_DIR,
    )

    # Add documents in small batches to avoid memory exhaustion
    total_batches = (len(chunks) + BATCH_SIZE - 1) // BATCH_SIZE
    for i in range(0, len(chunks), BATCH_SIZE):
        batch = chunks[i : i + BATCH_SIZE]
        batch_num = i // BATCH_SIZE + 1
        print(f"      Batch {batch_num}/{total_batches} ({len(batch)} chunks)...", flush=True)
        db.add_documents(batch)

    print(f"\nDONE. DB saved to {DB_DIR}/", flush=True)
    print(f"      Stored {len(chunks)} chunks across {len(all_docs)} documents", flush=True)


if __name__ == "__main__":
    build_vector_store()