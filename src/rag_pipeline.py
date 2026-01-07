from langchain_community.vectorstores import Chroma
from langchain_community.embeddings import FastEmbedEmbeddings, SentenceTransformerEmbeddings
try:
    from langchain.prompts import PromptTemplate
    from langchain.chains import RetrievalQA
except ImportError:
    from langchain_core.prompts import PromptTemplate
    from langchain.chains import RetrievalQA
from langchain_community.llms import HuggingFacePipeline
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM, pipeline

class RAGAgent:
    def __init__(self, vector_store_path="vector_store", model_download_ok=False):
        """
        Initialize the RAG Agent.
        :param vector_store_path: Path to the persisted ChromaDB.
        :param model_download_ok: Set to True if model download is feasible.
        """
        self.vector_store_path = vector_store_path
        self.download_ok = model_download_ok
        self.embeddings = None
        self.vector_store = None
        self.llm = None
        self.qa_chain = None
        
        if self.download_ok:
            self._initialize_components()
        else:
            print("Model download disabled/failed. Agent in mock mode.")

    def _initialize_components(self):
        # 1. Initialize Embeddings (matching Task 2)
        # Using FastEmbed for speed/compatibility if available
        try:
            self.embeddings = FastEmbedEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")
        except Exception as e:
            print(f"FastEmbed failed, trying SentenceTransformers: {e}")
            self.embeddings = SentenceTransformerEmbeddings(model_name="all-MiniLM-L6-v2")

        # 2. Load Vector Store
        try:
            self.vector_store = Chroma(persist_directory=self.vector_store_path, embedding_function=self.embeddings)
            print(f"Loaded vector store with {self.vector_store._collection.count()} documents")
        except Exception as e:
            print(f"Failed to load vector store: {e}")
            return

        # 3. Initialize LLM (Flan-T5-Small is mostly for demo on CPU)
        model_id = "google/flan-t5-small"
        tokenizer = AutoTokenizer.from_pretrained(model_id)
        model = AutoModelForSeq2SeqLM.from_pretrained(model_id)
        
        pipe = pipeline(
            "text2text-generation",
            model=model,
            tokenizer=tokenizer,
            max_length=512,
            temperature=0.1,
            top_p=0.9,
            repetition_penalty=1.1
        )
        
        self.llm = HuggingFacePipeline(pipeline=pipe)

        # 4. Create QA Chain
        prompt_template = """You are a financial analyst assistant for CrediTrust. Answer the question based ONLY on the following context. If you don't know, say "I don't have enough information".

Context:
{context}

Question: {question}

Answer:"""
        
        PROMPT = PromptTemplate(
            template=prompt_template, input_variables=["context", "question"]
        )
        
        self.qa_chain = RetrievalQA.from_chain_type(
            llm=self.llm,
            chain_type="stuff",
            retriever=self.vector_store.as_retriever(search_kwargs={"k": 5}),
            return_source_documents=True,
            chain_type_kwargs={"prompt": PROMPT}
        )
        print("RAG Agent Initialized.")

    def answer_question(self, question):
        if not self.qa_chain:
            return "Agent not fully initialized (Vector Store/Model connection missing)."
        
        result = self.qa_chain.invoke({"query": question})
        return {
            "answer": result["result"],
            "sources": [doc.page_content for doc in result["source_documents"]]
        }

if __name__ == "__main__":
    # Test execution
    agent = RAGAgent(model_download_ok=True) # Set to True to try
    response = agent.answer_question("Why are customers complaining about credit cards?")
    print("Answer:", response["answer"])
