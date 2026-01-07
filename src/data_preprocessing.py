import pandas as pd
import os
import re

def clean_text(text):
    """
    Cleans the input text by lowercasing and removing extra whitespace.
    Add more specific cleaning rules here if necessary.
    """
    if not isinstance(text, str):
        return ""
    text = text.lower()
    # Remove "masked" placeholders typically found in CFPB data like XXXX
    # text = re.sub(r'x{4,}', '', text) 
    # For now, we will keep it simple as per instructions (lowercase, remove likely boilerplate)
    text = re.sub(r'\s+', ' ', text).strip()
    return text

def load_and_process_data(input_path, output_path):
    print(f"Loading data from {input_path}...")
    
    # Define the columns we strictly need to save memory/time, or load all
    # "Product", "Consumer complaint narrative", "Company", "State", "Date received", "Issue", "Sub-issue"
    
    # We'll read in chunks to handle large files efficiently
    chunk_size = 50000
    chunks = []
    
    # Target products
    target_products = [
        "Credit card", 
        "Personal loan", 
        "Savings account", 
        "Money transfers"
        # Note: CFPB product names might vary slightly over years (e.g. "Credit card or prepaid card").
        # Detailed mapping might be needed.
    ]
    # We will normalize product names to match the targets.
    
    # Common mappings based on CFPB history:
    # "Credit card" -> also "Credit card or prepaid card" (we might need to filter subs)
    # instructions say: "Credit Cards", "Personal Loans", "Savings Accounts", "Money Transfers"
    # But dataset usually has singular: "Credit card", "Mortgage", etc.
    # We will accept exact matches or contains logic? 
    # Let's inspect unique values in EDA, but for strictly filtering:
    
    try:
        # First specific check for the file existence
        if not os.path.exists(input_path):
            raise FileNotFoundError(f"Input file not found: {input_path}")

        # Iterating through chunks
        for chunk in pd.read_csv(input_path, chunksize=chunk_size, low_memory=False, on_bad_lines='skip'):
            # 1. Filter empty narratives
            chunk = chunk.dropna(subset=['Consumer complaint narrative'])
            
            if chunk.empty:
                continue

            # 2. Filter products
            # We need to map the raw product names to our target categories
            # Let's see what they usually are. 
            # "Credit card or prepaid card" -> Credit card
            # "Checking or savings account" -> Savings account
            # "Money transfer, virtual currency, or money service" -> Money transfers
            # "Payday loan, title loan, or personal loan" -> Personal loan
            
            # Simplified filtering logic for now (can be refined in EDA)
            # We will look for the target keywords in the Product column
            
            def map_product(p):
                p = str(p).lower()
                if 'credit card' in p:
                    return 'Credit card'
                if 'personal loan' in p:
                    return 'Personal loan'
                if 'savings' in p:
                    return 'Savings account'
                if 'money transfer' in p:
                    return 'Money transfers'
                return None

            chunk['normalized_product'] = chunk['Product'].apply(map_product)
            chunk = chunk.dropna(subset=['normalized_product'])
            
            # Clean narratives
            chunk['cleaned_narrative'] = chunk['Consumer complaint narrative'].apply(clean_text)
            
            chunks.append(chunk)
            
    except Exception as e:
        print(f"Error processing data: {e}")
        print("Continuing with loaded chunks...")

    if chunks:
        full_df = pd.concat(chunks, ignore_index=True)
        print(f"Total records after filtering: {len(full_df)}")
        
        # Save
        os.makedirs(os.path.dirname(output_path), exist_ok=True)
        full_df.to_csv(output_path, index=False)
        print(f"Saved processed data to {output_path}")
    else:
        print("No data found matching criteria.")

if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", default="data/raw/complaints.csv", help="Input raw CSV file")
    parser.add_argument("--output", default="data/processed/filtered_complaints.csv", help="Output processed CSV file")
    args = parser.parse_args()
    
    load_and_process_data(args.input, args.output)
