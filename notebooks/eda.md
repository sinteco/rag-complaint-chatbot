# Exploratory Data Analysis (EDA) - CrediTrust Financial Complaint Chatbot

## Objective
Understand the structure, content, and quality of the complaint data and prepare it for the RAG pipeline.

## 1. Load Data
We will load the processed dataset `data/processed/filtered_complaints.csv`.



```python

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

```

    Dataset shape: (7122, 20)





<div>
<style scoped>
    .dataframe tbody tr th:only-of-type {
        vertical-align: middle;
    }

    .dataframe tbody tr th {
        vertical-align: top;
    }

    .dataframe thead th {
        text-align: right;
    }
</style>
<table border="1" class="dataframe">
  <thead>
    <tr style="text-align: right;">
      <th></th>
      <th>Date received</th>
      <th>Product</th>
      <th>Sub-product</th>
      <th>Issue</th>
      <th>Sub-issue</th>
      <th>Consumer complaint narrative</th>
      <th>Company public response</th>
      <th>Company</th>
      <th>State</th>
      <th>ZIP code</th>
      <th>Tags</th>
      <th>Consumer consent provided?</th>
      <th>Submitted via</th>
      <th>Date sent to company</th>
      <th>Company response to consumer</th>
      <th>Timely response?</th>
      <th>Consumer disputed?</th>
      <th>Complaint ID</th>
      <th>normalized_product</th>
      <th>cleaned_narrative</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>0</th>
      <td>02/06/25</td>
      <td>Money transfer, virtual currency, or money ser...</td>
      <td>Domestic (US) money transfer</td>
      <td>Other transaction problem</td>
      <td>NaN</td>
      <td>I am filing a complaint against cash app ( Blo...</td>
      <td>NaN</td>
      <td>Block, Inc.</td>
      <td>NC</td>
      <td>27263</td>
      <td>NaN</td>
      <td>Consent provided</td>
      <td>Web</td>
      <td>02/06/25</td>
      <td>Closed with explanation</td>
      <td>Yes</td>
      <td>NaN</td>
      <td>11969364</td>
      <td>Money transfers</td>
      <td>i am filing a complaint against cash app ( blo...</td>
    </tr>
    <tr>
      <th>1</th>
      <td>12/09/25</td>
      <td>Credit card</td>
      <td>General-purpose credit card or charge card</td>
      <td>Getting a credit card</td>
      <td>Problem getting a working replacement card</td>
      <td>Subject : Complaint Against Citibank Unlawful ...</td>
      <td>Company has responded to the consumer and the ...</td>
      <td>CITIBANK, N.A.</td>
      <td>NJ</td>
      <td>07006</td>
      <td>NaN</td>
      <td>Consent provided</td>
      <td>Web</td>
      <td>12/09/25</td>
      <td>Closed with explanation</td>
      <td>Yes</td>
      <td>NaN</td>
      <td>17885967</td>
      <td>Credit card</td>
      <td>subject : complaint against citibank unlawful ...</td>
    </tr>
    <tr>
      <th>2</th>
      <td>07/29/25</td>
      <td>Checking or savings account</td>
      <td>Checking account</td>
      <td>Problem with a lender or other company chargin...</td>
      <td>Transaction was not authorized</td>
      <td>On XX/XX/XXXXXXXX  I made a XXXX transfer to m...</td>
      <td>NaN</td>
      <td>Chime Financial Inc</td>
      <td>PA</td>
      <td>19082</td>
      <td>NaN</td>
      <td>Consent provided</td>
      <td>Web</td>
      <td>07/29/25</td>
      <td>Closed with explanation</td>
      <td>Yes</td>
      <td>NaN</td>
      <td>14943343</td>
      <td>Savings account</td>
      <td>on xx/xx/xxxxxxxx i made a xxxx transfer to my...</td>
    </tr>
    <tr>
      <th>3</th>
      <td>01/24/19</td>
      <td>Credit card or prepaid card</td>
      <td>General-purpose credit card or charge card</td>
      <td>Other features, terms, or problems</td>
      <td>Problem with rewards from credit card</td>
      <td>In XX/XX/2018 I applied for and was approved f...</td>
      <td>NaN</td>
      <td>AMERICAN EXPRESS COMPANY</td>
      <td>CA</td>
      <td>91343</td>
      <td>NaN</td>
      <td>Consent provided</td>
      <td>Web</td>
      <td>01/24/19</td>
      <td>Closed with explanation</td>
      <td>Yes</td>
      <td>NaN</td>
      <td>3132784</td>
      <td>Credit card</td>
      <td>in xx/xx/2018 i applied for and was approved f...</td>
    </tr>
    <tr>
      <th>4</th>
      <td>07/24/16</td>
      <td>Credit card</td>
      <td>NaN</td>
      <td>APR or interest rate</td>
      <td>NaN</td>
      <td>I have a Capital One credit card. I paid off m...</td>
      <td>NaN</td>
      <td>CAPITAL ONE FINANCIAL CORPORATION</td>
      <td>AL</td>
      <td>351XX</td>
      <td>NaN</td>
      <td>Consent provided</td>
      <td>Web</td>
      <td>07/24/16</td>
      <td>Closed with explanation</td>
      <td>Yes</td>
      <td>No</td>
      <td>2027303</td>
      <td>Credit card</td>
      <td>i have a capital one credit card. i paid off m...</td>
    </tr>
  </tbody>
</table>
</div>




## 2. Product Distribution
Analyze the distribution of complaints across the selected financial products.



```python

plt.figure(figsize=(10, 6))
sns.countplot(data=df, y='normalized_product', order=df['normalized_product'].value_counts().index)
plt.title('Distribution of Complaints by Product')
plt.xlabel('Number of Complaints')
plt.ylabel('Product')
plt.show()

print(df['normalized_product'].value_counts())

```


    
![png](eda_files/eda_3_0.png)
    


    normalized_product
    Credit card        2902
    Savings account    2258
    Money transfers    1498
    Personal loan       464
    Name: count, dtype: int64



## 3. Narrative Length Analysis
Calculate and visualize the length (word count) of the Consumer complaint narrative.



```python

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

```

    count    7122.000000
    mean      213.920247
    std       230.978735
    min         2.000000
    25%        94.000000
    50%       155.000000
    75%       269.000000
    max      5699.000000
    Name: word_count, dtype: float64



    
![png](eda_files/eda_5_1.png)
    



## 4. Missing Values Analysis
Identify the number of complaints with and without narratives (already filtered in preprocessing, but good to verify other fields).



```python

print(df.isnull().sum())

```

    Date received                      0
    Product                            0
    Sub-product                      176
    Issue                              0
    Sub-issue                       2113
    Consumer complaint narrative       0
    Company public response         4306
    Company                            0
    State                             90
    ZIP code                           0
    Tags                            5873
    Consumer consent provided?         0
    Submitted via                      0
    Date sent to company               0
    Company response to consumer       0
    Timely response?                   0
    Consumer disputed?              6932
    Complaint ID                       0
    normalized_product                 0
    cleaned_narrative                  0
    word_count                         0
    dtype: int64



## Summary of Findings
(To be filled after running the analysis)
- Key product insights:
- Narrative length distribution:

