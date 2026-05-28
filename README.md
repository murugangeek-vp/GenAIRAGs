# GenAIRAGs
Desc with all type RAG used in 2026 - Types of RAG (Retrieval-Augmented Generation)




**Advance RAG**
**Advanced RAG System (2026) — Runnable Example**
This example demonstrates:

✅ Query Rewriting
✅ Hybrid Search
✅ Metadata Filtering
✅ Re-ranking
✅ Context Building
✅ LLM Inference

**Architecture**
User Query
    ↓
Query Rewriter
    ↓
Hybrid Search
    ↓
Metadata Filter
    ↓
Re-ranker
    ↓
Context Builder
    ↓
LLM
    ↓
Final Answer

**Why Document is Used**

Document stores:
| Field        | Purpose              |
| ------------ | -------------------- |
| page_content | actual text          |
| metadata     | source/category/tags |

**Enterprise RAG Usage**
PDF
 ↓
Chunking
 ↓
Document Objects
 ↓
Embeddings
 ↓
Vector DB
 ↓
Retrieval
 ↓
LLM

**Modern 2026 LangChain Migration**
| Old Import             | New Import                       |
| ---------------------- | -------------------------------- |
| langchain.schema       | langchain_core.documents         |
| langchain.llms         | langchain_openai                 |
| langchain.vectorstores | langchain_community.vectorstores |
