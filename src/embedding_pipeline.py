import os
import pandas as pd
from langchain_community.document_loaders import DataFrameLoader
# New langchain structure often requires specific packages or direct imports
try:
    from langchain.text_splitter import RecursiveCharacterTextSplitter
except ImportError:
    from langchain_text_splitters import RecursiveCharacterTextSplitter

from langchain_community.embeddings import FastEmbedEmbeddings
from langchain_community.vectorstores import Chroma

def build_vector_store():
    # 1. Load Processed Data
    data_path = "data/processed/filtered_complaints.csv"
    if not os.path.exists(data_path):
        print("Processed data not found.")
        return

    df = pd.read_csv(data_path)
    print(f"Loaded {len(df)} records.")
    
    # Stratified Sampling (if dataset is large enough)
    # Target: ~10k-15k. If we have less, take all. 
    # If we have more, sample proportionally.
    target_size = 10000
    if len(df) > target_size:
        # Stratified sample
        df = df.groupby('normalized_product', group_keys=False).apply(
            lambda x: x.sample(int(np.rint(target_size * len(x) / len(df))))
        ).sample(frac=1).reset_index(drop=True)
        print(f"Sampled down to {len(df)} records.")
    
    # 2. Convert to LangChain Documents
    # We want 'cleaned_narrative' as page_content
    # Metadata should include relevant fields
    df['text'] = df['cleaned_narrative']
    loader = DataFrameLoader(df, page_content_column="text")
    documents = loader.load()
    
    # 3. Text Chunking
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=500,
        chunk_overlap=50,
        length_function=len,
        add_start_index=True,
    )
    chunks = text_splitter.split_documents(documents)
    print(f"Split {len(documents)} documents into {len(chunks)} chunks.")
    
    # 4. Embedding Model
    print("Loading embedding model (FastEmbed)...")
    embeddings = FastEmbedEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")
    
    # 5. Vector Store (ChromaDB)
    persist_directory = "vector_store"
    print(f"Creating ChromaDB at {persist_directory}...")
    
    # Process in batches to avoid memory issues
    batch_size = 5000
    for i in range(0, len(chunks), batch_size):
        batch = chunks[i:i+batch_size]
        if i == 0:
            vectordb = Chroma.from_documents(
                documents=batch, 
                embedding=embeddings,
                persist_directory=persist_directory
            )
        else:
            vectordb.add_documents(batch)
        print(f"Processed batch {i} - {i+len(batch)}")
        
    print("Vector embedding and indexing complete.")

if __name__ == "__main__":
    import numpy as np # Import inside mainly or top
    build_vector_store()
