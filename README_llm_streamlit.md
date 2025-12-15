# LawBot - RAG Application avec Streamlit

Application de RAG (Retrieval-Augmented Generation) pour répondre à des questions sur des documents PDF en utilisant des modèles légers.

## Modèles utilisés

- **Embedding Model**: `all-MiniLM-L6-v2` (sentence-transformers)
  - Modèle léger de ~22M paramètres
  - Produit des embeddings de dimension 384
  - Excellent pour la recherche sémantique

- **Chat Model**: `facebook/bart-base` (BART)
  - Modèle de ~140M paramètres
  - Bon pour la génération de texte conditionnelle
  - Respecte la contrainte <1B paramètres

- **Vector Store**: FAISS (Facebook AI Similarity Search)
  - Recherche rapide de similarité
  - Pas de dépendances lourdes comme PyArrow

## Installation

```powershell
cd C:\Users\hakimi\Desktop\RAG
pip install streamlit sentence-transformers transformers torch faiss-cpu pdfplumber
```

## Lancer l'application

```powershell
python -m streamlit run llm_streamlit.py
```

Ou si vous avez streamlit dans le PATH:

```powershell
streamlit run llm_streamlit.py
```

## Utilisation

1. **Téléverser un PDF**: Cliquez sur "Browse files" et sélectionnez votre document PDF (ex: CV, contrat, document légal)
2. **Indexation automatique**: L'application découpe le document en chunks et les indexe dans FAISS
3. **Poser des questions**: Tapez votre question dans la zone de texte
4. **Obtenir des réponses**: L'application:
   - Recherche les passages pertinents dans FAISS
   - Génère une réponse avec BART basée sur le contexte récupéré
   - Affiche l'historique de la conversation

## Architecture

```
┌─────────────────┐
│   PDF Upload    │
└────────┬────────┘
         │
         ▼
┌─────────────────┐
│  Text Extract   │ (pdfplumber)
└────────┬────────┘
         │
         ▼
┌─────────────────┐
│  Text Chunking  │ (500 chars)
└────────┬────────┘
         │
         ▼
┌─────────────────┐
│   Embedding     │ (all-MiniLM-L6-v2)
└────────┬────────┘
         │
         ▼
┌─────────────────┐
│  FAISS Index    │ (lawbot_DB/)
└─────────────────┘

┌─────────────────┐
│   User Query    │
└────────┬────────┘
         │
         ▼
┌─────────────────┐
│   Embedding     │
└────────┬────────┘
         │
         ▼
┌─────────────────┐
│ FAISS Search    │ (top-k=2)
└────────┬────────┘
         │
         ▼
┌─────────────────┐
│  Context Build  │
└────────┬────────┘
         │
         ▼
┌─────────────────┐
│  BART Generate  │
└────────┬────────┘
         │
         ▼
┌─────────────────┐
│     Answer      │
└─────────────────┘
```

## Stockage des données

- `lawbot_DB/faiss_index.bin`: Index FAISS des embeddings
- `lawbot_DB/documents.pkl`: Liste des chunks de texte

## Notes

- Le premier chargement téléchargera les modèles depuis Hugging Face (~200MB total)
- Les modèles sont mis en cache par Streamlit (`@st.cache_resource`)
- BART peut être lent sur CPU; considérez utiliser GPU si disponible
- Pour réinitialiser la base de données, supprimez le dossier `lawbot_DB/`

## Améliorations possibles

- Ajouter un slider pour ajuster `top_k` (nombre de passages récupérés)
- Implémenter un système de pagination pour l'historique
- Ajouter support pour d'autres formats (DOCX, TXT)
- Optimiser la taille des chunks et l'overlap
- Utiliser un modèle de génération plus performant si contrainte <1B est assouplie
