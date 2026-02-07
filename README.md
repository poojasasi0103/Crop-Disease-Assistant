# Context-Aware Crop Disease Assistant (RAG)

An "Agentic" advisory system that combines deep learning image classification with Retrieval-Augmented Generation (RAG) to provide grounded, expert-level advice for crop disease management.

## 🌟 Key Features
- **Disease Detection:** Built a ResNet50-based image classifier to identify plant diseases from photos.
- **RAG Architecture:** Utilized **ChromaDB** as a vector store to retrieve context from expert agricultural documents, significantly reducing LLM hallucinations.
- **Agentic Workflow:** Implemented a coordination layer that integrates visual findings with semantic search to generate comprehensive treatment plans.
- **Grounded Responses:** Ensures every piece of advice is traced back to the integrated knowledge base.

## 🛠 Tech Stack
- **Deep Learning:** PyTorch (ResNet50), TorchVision.
- **Vector Database:** ChromaDB.
- **Orchestration:** Python-based Agentic logic.
- **Retrieval:** Semantic context-retrieval utilizing custom embedding functions.

## 📂 Project Structure
```text
├── src/
│   ├── classifier/     # ResNet50 model and inference
│   ├── rag_engine/     # ChromaDB integration and retrieval
│   └── agent/          # Agentic controller and coordination
├── knowledge_base/     # Expert documents and research papers
├── requirements.txt
└── README.md
```

## 🚀 Getting Started
1. **Clone the repository.**
2. **Install dependencies:** `pip install -r requirements.txt`
3. **Initialize the vector store with your documents in `knowledge_base/`.**
4. **Run the assistant via the main interface.**

---
*Professional attribution: poojasasi124@gmail.com*
