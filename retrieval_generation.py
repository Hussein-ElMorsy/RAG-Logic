from dotenv import load_dotenv, find_dotenv
from langchain_chroma import Chroma
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_groq import ChatGroq
from langchain_classic.chains import RetrievalQA

_ = load_dotenv(find_dotenv())

vector_db_dir = r"C:\Users\HusseinEl-Morsy\OneDrive - IBM\Desktop\ML\RAGLogic\vector_db"
collection_name = "document_collection"

# loading the embedding model
embedding = HuggingFaceEmbeddings()

# initiate groq llm
llm = ChatGroq(
    model='llama-3.3-70b-versatile',
    temperature=0.0
)

# loading vector DB
vector_db = Chroma(
    collection_name=collection_name,
    embedding_function=embedding,
    persist_directory=vector_db_dir
)

retriver = vector_db.as_retriever()

qa_chain = RetrievalQA.from_chain_type(
    llm=llm,
    chain_type="stuff",
    retriever=retriver,
    return_source_documents=True
)

query = "What does the document say about Adaptive Radiation?"
response = qa_chain.invoke({"query":query})
print(response["result"])