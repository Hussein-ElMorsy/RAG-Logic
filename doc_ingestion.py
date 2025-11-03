from langchain_community.document_loaders import DirectoryLoader, UnstructuredFileLoader
from langchain_text_splitters import CharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma
import nltk

nltk.download("punkt_tab")

doc_dir = r"C:\Users\HusseinEl-Morsy\OneDrive - IBM\Desktop\ML\RAGLogic\docs"
vector_db_dir = r"C:\Users\HusseinEl-Morsy\OneDrive - IBM\Desktop\ML\RAGLogic\vector_db"
collection_name = "document_collection"

# loading the embedding model
embedding = HuggingFaceEmbeddings()

# directory loader
loader = DirectoryLoader(
    path=doc_dir,
    glob="./*.pdf",
    loader_cls=UnstructuredFileLoader
)

# load the docs
documents = loader.load()

# initialize the text splitter
text_splitter = CharacterTextSplitter(
    chunk_size = 2000,
    chunk_overlap = 500
)

# spilitting text into smaller chunks
text_chunks = text_splitter.split_documents(documents)

# creating the vector DB
vector_db = Chroma.from_documents(
    documents=text_chunks,
    embedding=embedding,
    persist_directory=vector_db_dir,
    collection_name=collection_name
)