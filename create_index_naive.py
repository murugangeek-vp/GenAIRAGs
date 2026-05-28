from dotenv import load_dotenv

load_dotenv()

from langchain_community.vectorstores import FAISS
from langchain_openai import OpenAIEmbeddings

texts = [
    "Refund policy is 30 days",
    "Shipping takes 5 business days",
    "Products can be exchanged within 7 days"
]

embeddings = OpenAIEmbeddings()

# Create FAISS DB
db = FAISS.from_texts(texts, embeddings)

# Save locally
db.save_local("faiss_index")

print("FAISS index created successfully")