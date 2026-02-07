class CropAssistantAgent:
    """
    Agentic controller that coordinates between Classification and RAG.
    """
    def __init__(self, classifier, rag_engine, llm_callback):
        self.classifier = classifier
        self.rag_engine = rag_engine
        self.llm_callback = llm_callback

    def handle_request(self, image_path=None, query=None):
        context = ""
        
        # 1. Image classification (if provided)
        if image_path:
            disease_id = self.classifier.predict(image_path)
            # In a real app, map ID to name
            context += f"Detected Disease ID: {disease_id}. "
            
        # 2. Retrieve grounded context from RAG
        if query:
            rag_context = self.rag_engine.query(query)
            context += f"Knowledge Base Context: {' '.join(rag_context)}"
            
        # 3. Final grounded generation via LLM
        final_prompt = f"Context: {context}
User Query: {query}
Provide a grounded advisory response:"
        return self.llm_callback(final_prompt)
