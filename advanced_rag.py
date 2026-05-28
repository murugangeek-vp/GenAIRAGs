from dotenv import load_dotenv
load_dotenv()

from langchain_openai import ChatOpenAI
from langchain_openai import OpenAIEmbeddings
from langchain_community.vectorstores import FAISS

from sentence_transformers import CrossEncoder

# -----------------------------
# Load Models
# -----------------------------

llm = ChatOpenAI(model="gpt-4.1")

embeddings = OpenAIEmbeddings()

reranker = CrossEncoder(
    'cross-encoder/ms-marco-MiniLM-L-6-v2'
)

# -----------------------------
# Load Vector DB
# -----------------------------

db = FAISS.load_local(
    "faiss_index",
    embeddings,
    allow_dangerous_deserialization=True
)

# -----------------------------
# Query Rewriting
# -----------------------------

def rewrite_query(query):

    prompt = f"""
    Rewrite the user query for better search retrieval.

    Query:
    {query}
    """

    response = llm.invoke(prompt)

    return response.content

# -----------------------------
# Hybrid Search
# -----------------------------

def hybrid_search(query):

    docs = db.similarity_search(
        query,
        k=5
    )

    return docs

# -----------------------------
# Metadata Filtering
# -----------------------------

def metadata_filter(docs, category):

    filtered = []

    for doc in docs:

        if doc.metadata.get("category") == category:
            filtered.append(doc)

    return filtered

# -----------------------------
# Re-ranking
# -----------------------------

def rerank(query, docs):

    pairs = [
        (query, doc.page_content)
        for doc in docs
    ]
    scores = reranker.predict(pairs)

    ranked = sorted(
        zip(scores, docs),
        reverse=True,
        key=lambda x: x[0]
    )

    return [doc for score, doc in ranked]

# -----------------------------
# Context Builder
# -----------------------------

def build_context(docs):

    context = "\n".join([
        doc.page_content
        for doc in docs
    ])

    return context

# -----------------------------
# Final RAG Pipeline
# -----------------------------

def ask_rag(query):

    print("\nOriginal Query:")
    print(query)

    # Query Rewriting
    rewritten_query = rewrite_query(query)

    print("\nRewritten Query:")
    print(rewritten_query)

    # Hybrid Search
    docs = hybrid_search(rewritten_query)

    # Metadata Filtering
    docs = metadata_filter(
        docs,
        category="refund"
    )

    # Re-ranking
    ranked_docs = rerank(
        rewritten_query,
        docs
    )

    # Context Building
    context = build_context(
        ranked_docs[:3]
    )

    print("\nRetrieved Context:")
    print(context)

    # Final Prompt
    final_prompt = f"""
    Answer based on context only.

    Context:
    {context}

    Question:
    {query}
    """

    response = llm.invoke(final_prompt)

    return response.content

# -----------------------------
# Run
# -----------------------------

answer = ask_rag(
   "i need priority support?"
   # "i need support?"
   # "Pls fix my problem on priority?"
   # "h I got prioty?"
   # "How can I return my order?"
   # "What is refund policy?"
)

print("\nFinal Answer:")
print(answer)