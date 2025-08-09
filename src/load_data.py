import pandas as pd
import os

# --- Configuration ---
# This creates a reliable path to the data file
# It goes one level up from 'src' to the main project folder, then into 'data'
DATA_FILE = os.path.join(os.path.dirname(__file__), '..', 'data', 'cryptotoken_full.csv')

# --- Main Execution ---
def main():
    """
    Loads and provides an initial analysis of the trading data.
    """
    print(f"Attempting to load data from: {os.path.abspath(DATA_FILE)}")

    # Check if the file exists before trying to load it
    if not os.path.exists(DATA_FILE):
        print(f"Error: Data file not found!")
        print("Please make sure 'cryptotoken_full.csv' is in the 'data' folder.")
        return

    # Load the data into a pandas DataFrame
    df = pd.read_csv(DATA_FILE)

    print("\n--- Data Loaded Successfully! ---\n")

    # --- Initial Analysis ---
    print("1. First 5 rows of the dataset:")
    print(df.head())

    print("\n2. Core information about the dataset (columns, data types, null values):")
    df.info()

    print("\n3. Descriptive statistics (mean, std, min, max, etc.):")
    print(df.describe())

if __name__ == "__main__":
    main()