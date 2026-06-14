import streamlit as st

from sentence_transformers import SentenceTransformer

@st.cache_resource
def load_model():

    return SentenceTransformer(
        'all-MiniLM-L6-v2'
    )

model = load_model()

def create_embeddings(chunks):

    embeddings = model.encode(chunks)

    return embeddings

def embed_query(question):

    return model.encode([question])