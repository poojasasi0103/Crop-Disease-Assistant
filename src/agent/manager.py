class CropAssistantAgent:
    """
    Agentic controller that coordinates between PlantVillage Classification and RAG.
    """
    def __init__(self, classifier, rag_engine, llm_callback):
        self.classifier = classifier
        self.rag_engine = rag_engine
        self.llm_callback = llm_callback

    def handle_request(self, image_path=None, query=None):
        classification_result = ""
        
        # 1. Image classification (identify crop and disease)
        if image_path:
            label = self.classifier.predict(image_path)
            classification_result = f"The image shows: {label.replace('___', ' - ').replace('_', ' ')}. "
            
        # 2. Retrieve grounded context from RAG for that specific crop/disease
        retrieval_query = query if query else classification_result
        rag_context = self.rag_engine.query(retrieval_query)
        
        # 3. Final grounded generation via LLM
        final_prompt = (
            f"Classification: {classification_result}\n"
            f"Context from Expert Database: {' '.join(rag_context)}\n"
            f"User Query: {query}\n"
            "Provide a grounded, expert advisory response based on the classification and context:"
        )
        return self.llm_callback(final_prompt)