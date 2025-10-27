"""
Script to download Wholesale customers dataset from UCI repository
"""

import pandas as pd
import urllib.request

print("Downloading Wholesale customers dataset from UCI repository...")

# URL for the dataset
url = "https://archive.ics.uci.edu/ml/machine-learning-databases/00292/Wholesale%20customers%20data.csv"

try:
    # Download the data
    print(f"Downloading from: {url}")
    urllib.request.urlretrieve(url, "data/Wholesale_customers_data.csv")
    print("[OK] Download complete!")
    
    # Verify the data
    df = pd.read_csv("data/Wholesale_customers_data.csv")
    print(f"\n[OK] Data loaded successfully")
    print(f"  Shape: {df.shape}")
    print(f"  Columns: {df.columns.tolist()}")
    print(f"\nFirst few rows:")
    print(df.head())
    
except Exception as e:
    print(f"[ERROR] Error downloading data: {e}")
    print("\nAlternative: Please manually download from:")
    print("https://archive.ics.uci.edu/ml/machine-learning-databases/00292/")
    print("and save as data/Wholesale_customers_data.csv")

