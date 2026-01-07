import pandas as pd
import os
from src.rag_pipeline import RAGAgent

def evaluate_rag():
    questions = [
        "Why are users complaining about credit cards?",
        "What are the common issues with money transfers?",
        "How do customers feel about overdraft fees?",
        "Are there any recurring fraud issues?",
        "What solutions do customers suggest for loan applications?"
    ]
    
    # Initialize Agent
    # If model download failed previously, this might fail or mock.
    # We will wrap in try-except to handle partial state.
    try:
        agent = RAGAgent(model_download_ok=True)
    except Exception as e:
        print(f"Agent initialization failed (Network/Environment issue): {e}")
        # Proceed with mock for demonstration of pipeline structure
        agent = None

    results = []
    
    for q in questions:
        print(f"Evaluating: {q}")
        if agent and agent.qa_chain:
            try:
                response = agent.answer_question(q)
                answer = response['answer']
                sources = response['sources']
            except Exception as e:
                answer = f"Error: {e}"
                sources = []
        else:
            # Mock response for when local LLM/VectorStore is unavailable
            answer = "[Mock Answer] based on context..." if agent else "Agent not available"
            sources = ["Mock Source 1", "Mock Source 2"]
            
        results.append({
            "Question": q,
            "Generated Answer": answer,
            "Retrieved Sources": str(sources[:2]), # Store first 2 sources
            "Quality Score": "", # To be filled manually
            "Comments": ""
        })
        
    df = pd.DataFrame(results)
    output_path = "notebooks/evaluation_results.csv"
    df.to_csv(output_path, index=False)
    print(f"Evaluation saved to {output_path}")

if __name__ == "__main__":
    evaluate_rag()
