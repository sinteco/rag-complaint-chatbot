# CrediTrust Financial RAG Complaint Chatbot

## Overview
This project builds a **Retrieval-Augmented Generation (RAG)** agent for **CrediTrust Financial**. The goal is to transform raw, unstructured customer complaint data into a strategic asset. The chatbot empowers internal teams (Product, Support, Compliance) to ask natural language questions about customer pain points and receive evidence-backed answers.

## Business Objective
CrediTrust Financial faces bottlenecks in identifying critical issues from thousands of monthly complaints. This tool aims to:
- **Decrease time-to-insight** for Product Managers from days to minutes.
- **Democratize data access** for non-technical teams.
- **Enable proactive resolution** of emerging issues.

## Technical Solution
The system uses a RAG architecture:
1. **Data Source**: [CFPB Consumer Complaint Database](https://www.consumerfinance.gov/data-research/consumer-complaints/).
2. **Preprocessing**: Filters for key products (Credit Card, Loans, Savings, Money Transfers) and cleans narratives.
3. **Embeddings**: Chunks text and generates vector embeddings (using models like `all-MiniLM-L6-v2`).
4. **Vector Store**: Stores embeddings in **ChromaDB** for semantic retrieval.
5. **LLM Integration**: Retrieves relevant complaint context and synthesizes answers using a Large Language Model (LLM).

## Project Structure
```
rag-complaint-chatbot/
├── data/
│   ├── raw/                # Raw CSV downloads
│   └── processed/          # Cleaned and filtered data
├── notebooks/              # Jupyter notebooks for EDA and experiments
├── src/                    # Source code for pipelines and app
├── vector_store/           # Persisted ChromaDB index
├── app.py                  # Gradio/Streamlit UI entry point
├── requirements.txt        # Python dependencies
└── README.md               # Project documentation
```

## Setup and Installation

### Prerequisites
- Python 3.10+
- `pip`

### Installation
1. Clone the repository:
   ```bash
   git clone https://github.com/sinteco/rag-complaint-chatbot.git
   cd rag-complaint-chatbot
   ```

2. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```

## Usage

### 1. Data Processing
Download and preprocess the complaint data:
```bash
# This script usually expects data/raw/complaints.csv to exist
# You can download a sample via the CFPB API or use the script's defaults
python src/data_preprocessing.py
```

### 3. Embedding Pipeline (Task 2)
Run the embedding pipeline to chunk narratives and build the vector store:
```bash
python src/embedding_pipeline.py
```
*Note: This script uses `sentence-transformers/all-MiniLM-L6-v2` and requires a stable internet connection for the initial model download.*

### 4. RAG Pipeline (Task 3)
Run the qualitative evaluation script to test the RAG agent:
```bash
python src/evaluation.py
```
*Note: This requires the `vector_store` to be populated and valid HuggingFace models (`flan-t5-small`, `all-MiniLM-L6-v2`) to be downloaded.*

### 5. Chat Interface (Task 4)
Launch the Gradio web interface:
```bash
python app.py
```
*Access the UI at `http://127.0.0.1:7860`. The app will auto-detect model availability and switch to mock mode if downloads fail.*

### 6. Exploratory Data Analysis
View the EDA notebook:
```bash
jupyter notebook notebooks/eda.ipynb
```

*(Upcoming tasks: Embedding pipeline, RAG implementation, and UI)*

## License
MIT
