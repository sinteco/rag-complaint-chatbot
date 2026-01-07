import pandas as pd
try:
    df = pd.read_csv("data/raw/complaints.csv", on_bad_lines='skip')
    print("Unique Products:", df['Product'].unique())
    print("Head:", df.head(1).to_dict())
    print("Count:", len(df))
except Exception as e:
    print(e)
