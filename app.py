import gradio as gr
from src.rag_pipeline import RAGAgent

# Initialize Agent
print("Initializing RAG Agent...")
try:
    # Try to initialize with real models
    # Set to False to bypass download for demo/UI testing in constrained environments
    use_real_models = False # Change to True if network permits
    if use_real_models:
        agent = RAGAgent(model_download_ok=True)
    else:
        print("Using Mock Mode for UI Demo (Network constraints)")
        agent = None
except Exception as e:
    print(f"Warning: Failed to load models ({e}). Apps will run in mock mode.")
    agent = None

def chat_function(message, history):
    if agent and agent.qa_chain:
        try:
            response = agent.answer_question(message)
            answer = response['answer']
            sources = response['sources']
            
            # Format sources for display
            formatted_sources = "\n\n".join([f"**Source {i+1}:** {s}" for i, s in enumerate(sources)])
            
            return f"{answer}\n\n---\n**Retrieved Context:**\n{formatted_sources}"
        except Exception as e:
            return f"Error responding: {str(e)}"
    else:
        # Mock Response
        return (
            f"**[Mock Output] Agent not fully available.**\n\n"
            f"You asked: '{message}'\n\n"
            f"Here is a simulated response based on typical complaints:\n"
            f"Customers often mention high interest rates and unexpected fees as primary concerns."
            f"\n\n---\n**Mock Sources:**\n"
            f"1. 'interest rate was raised without notice...'\n"
            f"2. 'charged a late fee despite paying on time...'"
        )

# Gradio Interface
with gr.Blocks(theme=gr.themes.Soft()) as demo:
    gr.Markdown("# CrediTrust Financial Complaint Chatbot")
    gr.Markdown("Ask questions about customer complaints to get AI-synthesized answers based on real data.")
    
    chatbot = gr.ChatInterface(
        fn=chat_function,
        examples=[
            "Why are users complaining about credit cards?",
            "What issues are reported regarding money transfers?",
            "Are there recurring fraud patterns?",
        ],
        title="CrediTrust RAG Agent",
        description="Powered by LangChain & ChromaDB",
    )

if __name__ == "__main__":
    demo.launch()
