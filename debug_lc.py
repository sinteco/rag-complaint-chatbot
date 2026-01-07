import langchain
print("LangChain version:", langchain.__version__)
try:
    from langchain.chains import RetrievalQA
    print("Imported RetrievalQA from langchain.chains")
except ImportError as e:
    print("Failed langchain.chains:", e)

try:
    from langchain.prompts import PromptTemplate
    print("Imported PromptTemplate from langchain.prompts")
except ImportError as e:
    print("Failed langchain.prompts:", e)
