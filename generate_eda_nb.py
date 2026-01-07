import nbformat as nbf

nb = nbf.v4.new_notebook()

text_intro = nbf.v4.new_markdown_cell("""
# Exploratory Data Analysis (EDA) - CrediTrust Financial Complaint Chatbot

## Objective
Understand the structure, content, and quality of the complaint data and prepare it for the RAG pipeline.

## 1. Load Data
We will load the processed dataset `data/processed/filtered_complaints.csv`.
""")

code_load = nbf.v4.new_code_cell("""
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# Configure visual settings
sns.set(style="whitegrid")
plt.rcParams['figure.figsize'] = (12, 6)

# Load data
df = pd.read_csv('../data/processed/filtered_complaints.csv')
print(f"Dataset shape: {df.shape}")
df.head()
""")

text_dist = nbf.v4.new_markdown_cell("""
## 2. Product Distribution
Analyze the distribution of complaints across the selected financial products.
""")

code_dist = nbf.v4.new_code_cell("""
plt.figure(figsize=(10, 6))
sns.countplot(data=df, y='normalized_product', order=df['normalized_product'].value_counts().index)
plt.title('Distribution of Complaints by Product')
plt.xlabel('Number of Complaints')
plt.ylabel('Product')
plt.show()

print(df['normalized_product'].value_counts())
""")

text_len = nbf.v4.new_markdown_cell("""
## 3. Narrative Length Analysis
Calculate and visualize the length (word count) of the Consumer complaint narrative.
""")

code_len = nbf.v4.new_code_cell("""
# Calculate word count
df['word_count'] = df['cleaned_narrative'].apply(lambda x: len(str(x).split()))

# Describe statistics
print(df['word_count'].describe())

# Histogram
plt.figure(figsize=(12, 6))
sns.histplot(df['word_count'], bins=50, kde=True)
plt.title('Distribution of Complaint Narrative Word Counts')
plt.xlabel('Word Count')
plt.xlim(0, 1000) # Limiting x-axis to see the bulk of distribution
plt.show()
""")

text_missing = nbf.v4.new_markdown_cell("""
## 4. Missing Values Analysis
Identify the number of complaints with and without narratives (already filtered in preprocessing, but good to verify other fields).
""")

code_missing = nbf.v4.new_code_cell("""
print(df.isnull().sum())
""")

text_conclusion = nbf.v4.new_markdown_cell("""
## Summary of Findings
(To be filled after running the analysis)
- Key product insights:
- Narrative length distribution:
""")

nb.cells = [text_intro, code_load, text_dist, code_dist, text_len, code_len, text_missing, code_missing, text_conclusion]

with open('notebooks/eda.ipynb', 'w') as f:
    nbf.write(nb, f)

print("Created notebooks/eda.ipynb")
