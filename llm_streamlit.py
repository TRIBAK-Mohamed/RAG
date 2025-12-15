import streamlit as st
import pdfplumber
from langchain_community.vectorstores import Chroma
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain.text_splitter import CharacterTextSplitter
from langchain.schema import Document
from transformers import pipeline
import os
import io
import shutil

# Configuration globale
EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
LLM_MODEL = "google/flan-t5-base"  # Modèle local pour la génération
VECTOR_STORE_DIRECTORY = "./rag_DB"
VECTOR_STORE_COLLECTION = "rag-chroma"

@st.cache_resource
def load_embeddings():
    """Charge le modèle d'embeddings all-MiniLM-L6-v2."""
    return HuggingFaceEmbeddings(
        model_name=EMBEDDING_MODEL,
        model_kwargs={'device': 'cpu'},
        encode_kwargs={'normalize_embeddings': True}
    )

@st.cache_resource
def load_llm_model():
    """Charge le modèle LLM local pour la génération de réponses."""
    return pipeline(
        "text2text-generation",
        model=LLM_MODEL,
        max_length=512,
        device=-1  # CPU
    )

def read_pdf_from_upload(uploaded_file):
    """Extract text from an uploaded PDF file."""
    try:
        with pdfplumber.open(io.BytesIO(uploaded_file.read())) as pdf:
            text = "".join([page.extract_text() or "" for page in pdf.pages])
            return text
    except Exception as e:
        st.error(f"Erreur lors de la lecture du PDF: {e}")
        return ""

def split_documents(documents, chunk_size=500, chunk_overlap=50):
    """Split documents into smaller chunks."""
    text_splitter = CharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        separator="\n"
    )
    return text_splitter.split_documents(documents)

def create_vector_store(documents):
    """Create or update the vector store with new documents."""
    embeddings = load_embeddings()
    doc_splits = split_documents(documents)
    
    # Supprimer l'ancienne base si elle existe
    if os.path.exists(VECTOR_STORE_DIRECTORY):
        shutil.rmtree(VECTOR_STORE_DIRECTORY)
    
    db = Chroma.from_documents(
        documents=doc_splits,
        embedding=embeddings,
        persist_directory=VECTOR_STORE_DIRECTORY,
        collection_name=VECTOR_STORE_COLLECTION,
    )
    return len(doc_splits)

def initialize_vector_store():
    """Initialize the Chroma vector store for retrieval."""
    embeddings = load_embeddings()
    
    if not os.path.exists(VECTOR_STORE_DIRECTORY):
        return None
    
    return Chroma(
        persist_directory=VECTOR_STORE_DIRECTORY,
        embedding_function=embeddings,
        collection_name=VECTOR_STORE_COLLECTION,
    )

def retrieve_from_db(question, k=3):
    """Retrieve context and generate answer."""
    db = initialize_vector_store()
    
    if db is None:
        return "❌ Aucune base de données trouvée. Exécutez d'abord 'python pdf.py'"
    
    # Recherche de similarité
    try:
        docs = db.similarity_search(question, k=k)
        
        if not docs:
            return "❌ Aucun document pertinent trouvé dans la base."
        
        # Construire le contexte
        context = "\n\n".join([doc.page_content for doc in docs])
        
        # Charger le modèle LLM
        llm = load_llm_model()
        
        # Créer le prompt optimisé pour FLAN-T5
        prompt = f"""Answer the question based on the context.

Context: {context[:800]}

Question: {question}

Answer:"""
        
        # Générer la réponse
        response = llm(prompt, max_new_tokens=200, do_sample=True, temperature=0.7)
        answer = response[0]['generated_text']
        
        return answer
        
    except Exception as e:
        return f"❌ Erreur lors de la recherche: {str(e)}"

# Interface Streamlit
st.set_page_config(
    page_title="RAG CV Chatbot",
    page_icon="📄",
    layout="wide"
)

st.title("📄 RAG Chatbot - Assistant Documents")
st.markdown("*Uploadez vos documents et posez des questions*")

# Session history
if "history" not in st.session_state:
    st.session_state["history"] = []
if "documents_loaded" not in st.session_state:
    st.session_state["documents_loaded"] = False

# Chargement des modèles
with st.spinner("🔄 Chargement des modèles (peut prendre 1-2 minutes la première fois)..."):
    embeddings = load_embeddings()
    llm = load_llm_model()

# Section d'upload de documents
st.markdown("### 📤 Charger vos documents")
uploaded_files = st.file_uploader(
    "Choisissez un ou plusieurs fichiers PDF",
    type=["pdf"],
    accept_multiple_files=True,
    help="Uploadez les documents PDF que vous souhaitez interroger"
)

if uploaded_files:
    if st.button("🔄 Indexer les documents", type="primary"):
        with st.spinner("📚 Traitement et indexation des documents..."):
            documents = []
            for uploaded_file in uploaded_files:
                text = read_pdf_from_upload(uploaded_file)
                if text:
                    documents.append(Document(
                        page_content=text,
                        metadata={"source": uploaded_file.name}
                    ))
            
            if documents:
                num_chunks = create_vector_store(documents)
                st.session_state["documents_loaded"] = True
                st.success(f"✅ {len(documents)} document(s) indexé(s) avec {num_chunks} segments!")
                st.rerun()
            else:
                st.error("❌ Aucun texte extrait des documents.")

if not st.session_state["documents_loaded"] and not os.path.exists(VECTOR_STORE_DIRECTORY):
    st.info("👆 Uploadez vos documents PDF ci-dessus pour commencer!")
    st.stop()

st.success("✅ Documents prêts! Vous pouvez poser vos questions ci-dessous.")
st.markdown("---")

# Layout en colonnes
col1, col2 = st.columns([2, 1])

with col1:
    st.markdown("### 💬 Posez votre question")
    question = st.text_input(
        "Question:",
        placeholder="Ex: Quelle est mon expérience professionnelle?",
        label_visibility="collapsed"
    )
    
    if st.button("🚀 Obtenir la réponse", type="primary", use_container_width=True):
        if question:
            with st.spinner("🔍 Recherche dans le CV et génération de la réponse..."):
                answer = retrieve_from_db(question, k=3)
                
                st.session_state["history"].append({
                    "question": question,
                    "answer": answer
                })
                
                st.markdown("#### 💡 Réponse:")
                st.info(answer)
        else:
            st.warning("⚠️ Veuillez entrer une question.")

with col2:
    st.markdown("### ℹ️ Configuration")
    st.write(f"**Embedding:** all-MiniLM-L6-v2")
    st.write(f"**LLM:** {LLM_MODEL}")
    st.write(f"**Type:** Modèle Local")
    
    st.markdown("---")
    
    st.markdown("**📌 Exemples de questions:**")
    st.markdown("""
    - Résume le document principal
    - Quelles sont les informations clés?
    - Quels sont les points importants?
    - Explique le contenu
    """)
    
    st.markdown("---")
    
    if st.button("🔄 Réinitialiser l'historique"):
        st.session_state["history"] = []
        st.rerun()
    
    if st.button("🗑️ Supprimer les documents"):
        if os.path.exists(VECTOR_STORE_DIRECTORY):
            shutil.rmtree(VECTOR_STORE_DIRECTORY)
        st.session_state["documents_loaded"] = False
        st.session_state["history"] = []
        st.success("Documents supprimés!")
        st.rerun()

# Display history
if st.session_state["history"]:
    st.markdown("---")
    st.markdown("### 📜 Historique des conversations")
    
    for i, interaction in enumerate(reversed(st.session_state["history"]), 1):
        num = len(st.session_state['history']) - i + 1
        with st.expander(f"💬 Conversation {num}: {interaction['question'][:60]}..."):
            st.markdown(f"**❓ Question:** {interaction['question']}")
            st.markdown(f"**💡 Réponse:** {interaction['answer']}")