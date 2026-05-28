from dotenv import load_dotenv

load_dotenv()

from langchain_community.vectorstores import FAISS
from langchain_openai import OpenAIEmbeddings
from langchain_core.documents import Document

documents = [

    Document(
        page_content="Refund policy allows returns within 30 days",
        metadata={"category": "refund"}
    ),

    Document(
        page_content="Shipping takes 5 business days",
        metadata={"category": "shipping"}
    ),

    Document(
        page_content="Premium customers get priority support",
        metadata={"category": "support"}
    ),

    Document(
        page_content="Refund requests require invoice copy",
        metadata={"category": "refund"}
    ),
]

embeddings = OpenAIEmbeddings()

db = FAISS.from_documents(documents, embeddings)

db.save_local("faiss_index")

print("FAISS index created")