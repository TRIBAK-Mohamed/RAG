import os
import pdfplumber
from langchain_community.vectorstores import Chroma
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain.text_splitter import CharacterTextSplitter
from langchain.schema import Document

# Configuration globale
PDF_DIRECTORY = "./documents"
VECTOR_STORE_DIRECTORY = "./rag_DB"
VECTOR_STORE_COLLECTION = "rag-chroma"
EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"

def get_embeddings():
    """Créer l'objet embeddings pour all-MiniLM-L6-v2."""
    return HuggingFaceEmbeddings(
        model_name=EMBEDDING_MODEL,
        model_kwargs={'device': 'cpu'},
        encode_kwargs={'normalize_embeddings': True}
    )

def read_pdf(file_path):
    """Extract text from a PDF file."""
    try:
        with pdfplumber.open(file_path) as pdf:
            text = "".join([page.extract_text() or "" for page in pdf.pages])
            if not text.strip():
                print(f"⚠️ Attention: {file_path} semble vide")
            return text
    except Exception as e:
        print(f"❌ Erreur lors de la lecture de {file_path}: {e}")
        return ""

def load_documents_from_directory(directory_path):
    """Load PDF documents from a specified directory."""
    documents = []
    for file in os.listdir(directory_path):
        if file.endswith(".pdf"):
            file_path = os.path.join(directory_path, file)
            text = read_pdf(file_path)
            if text:
                documents.append(Document(
                    page_content=text,
                    metadata={"source": file}
                ))
    return documents

def split_documents(documents, chunk_size=500, chunk_overlap=50):
    """Split documents into smaller chunks for vector storage."""
    text_splitter = CharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        separator="\n"
    )
    return text_splitter.split_documents(documents)

def ingest_into_vector_store(documents):
    """Ingest documents into the Chroma vector store."""
    print("📄 Découpage des documents en chunks...")
    doc_splits = split_documents(documents)
    print(f"✂️ {len(doc_splits)} chunks créés")
    
    print(f"🔄 Chargement du modèle d'embedding: {EMBEDDING_MODEL}")
    embeddings = get_embeddings()
    
    print("💾 Indexation dans Chroma...")
    db = Chroma.from_documents(
        documents=doc_splits,
        embedding=embeddings,
        persist_directory=VECTOR_STORE_DIRECTORY,
        collection_name=VECTOR_STORE_COLLECTION,
    )
    
    print(f"✅ {len(doc_splits)} chunks indexés avec succès dans {VECTOR_STORE_DIRECTORY}")

def initialize_vector_store():
    """Initialize the Chroma vector store for retrieval."""
    embeddings = get_embeddings()
    
    return Chroma(
        persist_directory=VECTOR_STORE_DIRECTORY,
        embedding_function=embeddings,
        collection_name=VECTOR_STORE_COLLECTION,
    )

def main():
    print(f"🔍 Recherche de fichiers PDF dans '{PDF_DIRECTORY}'...")
    
    # Créer le dossier s'il n'existe pas
    if not os.path.exists(PDF_DIRECTORY):
        os.makedirs(PDF_DIRECTORY)
        print(f"📁 Dossier '{PDF_DIRECTORY}' créé.")
        print(f"⚠️ Placez vos fichiers PDF dans ce dossier et relancez le script.")
        return
    
    documents = load_documents_from_directory(PDF_DIRECTORY)
    
    if documents:
        print(f"📚 {len(documents)} fichier(s) PDF trouvé(s)")
        ingest_into_vector_store(documents)
    else:
        print(f"❌ Aucun fichier PDF trouvé dans '{PDF_DIRECTORY}'")
        print("📌 Placez vos fichiers PDF dans ce dossier et relancez.")

if __name__ == "__main__":
    main()