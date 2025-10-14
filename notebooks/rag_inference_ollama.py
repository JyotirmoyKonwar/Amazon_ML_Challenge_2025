import ollama
import pandas as pd
import numpy as np
from tqdm import tqdm
import re
import time
import chromadb
from chromadb.utils import embedding_functions
import os

# --- Configuration ---
TRAIN_DATA_PATH = 'dataset/train.csv'
TEST_DATA_PATH = 'dataset/test.csv'
OUTPUT_CSV_PATH = 'test_out.csv'
DB_PATH = "./chroma_db" # Path to store the persistent vector database

# Ollama models
EMBEDDING_MODEL = 'nomic-embed-text:v1.5'
GENERATOR_MODEL = 'qwen:7b'  # Or 'qwen:7b', 'mistral', etc.

# RAG settings
NUM_NEIGHBORS = 5  # Number of similar items to retrieve for context

def get_embedding(text: str, model: str, embedding_dim: int):
    """Generates an embedding for a given text using the specified Ollama model."""
    try:
        response = ollama.embeddings(model=model, prompt=text)
        return response["embedding"]
    except Exception as e:
        print(f"Error getting embedding: {e}")
        # Return a zero vector of the correct dimension on error
        return [0.0] * embedding_dim

def get_model_embedding_dimension(model_name: str) -> int:
    """Gets the embedding dimension for a given Ollama model."""
    try:
        print(f"Fetching details for model: {model_name}")
        details = ollama.show(model_name)
        # Example parameter string: "embedding, 768, ...""
        params = details.get('parameters', '')
        dim_match = re.search(r'(\d+)\s*$', params.split('\n')[0])
        if dim_match:
            return int(dim_match.group(1))
    except Exception as e:
        print(f"Could not determine embedding dimension for {model_name}: {e}. Defaulting to 768.")
    return 768 # Fallback to a common dimension

def build_or_load_vector_store(df: pd.DataFrame, embedding_dim: int):
    """Builds a persistent ChromaDB vector store or loads it if it exists."""
    print("Building ChromaDB vector store from training data...")
    
    # Create a text representation for each product in the training data
    # This text will be used for embedding
    df['embedding_text'] = df.apply(
        lambda row: f"Item Description: {row['catalog_content']}",
        axis=1
    )
    
    # Use a persistent client to save the DB to disk
    client = chromadb.PersistentClient(path=DB_PATH)
    
    # Create a collection. If it exists, delete it for a clean run.
    collection_name = "product_prices"
    
    # Check if the collection already exists and has the correct number of items
    existing_collections = [col.name for col in client.list_collections()]
    if collection_name in existing_collections:
        collection = client.get_collection(name=collection_name)
        if collection.count() == len(df):
            print(f"Found existing ChromaDB collection '{collection_name}' with {collection.count()} items. Loading...")
            return collection
        else:
            print(f"Existing collection is outdated. Deleting and rebuilding.")
            client.delete_collection(name=collection_name)

    print(f"Creating new collection '{collection_name}'.")
    collection = client.create_collection(name=collection_name)
    
    # Generate embeddings for all products in batches for efficiency
    print(f"Generating embeddings for {len(df)} products using '{EMBEDDING_MODEL}'...")
    batch_size = 32
    all_embeddings = []
    for i in tqdm(range(0, len(df), batch_size), desc="Embedding Training Data"):
        batch_texts = df['embedding_text'][i:i+batch_size].tolist()
        response = ollama.embeddings(model=EMBEDDING_MODEL, prompt=batch_texts)
        all_embeddings.extend([r['embedding'] for r in response])

    # Prepare data for ChromaDB
    ids = [str(i) for i in df.index]
    documents = df['catalog_content'].tolist()
    metadatas = df[['price']].to_dict('records')
    
    # Add the data to the collection
    collection.add(embeddings=all_embeddings, documents=documents, ids=ids, metadatas=metadatas)
    
    print(f"ChromaDB collection '{collection_name}' built successfully with {collection.count()} vectors.")
    return collection

def create_rag_prompt(test_item_content: str, similar_items: pd.DataFrame) -> str:
    """Creates a detailed prompt for the generator LLM using retrieved context."""
    
    context_str = "Here are some similar products and their prices:\n\n"
    for _, item in similar_items.iterrows():
        context_str += f"- Product: {item['catalog_content']}\n  Price: ${item['price']:.2f}\n\n"
    
    # This new prompt uses a Chain-of-Thought approach to guide the model.
    prompt = f"""You are an expert e-commerce pricing analyst. Your task is to predict the price for a new product. Follow these steps carefully.

### Step 1: Analyze the Context
First, review the following similar products and their prices to understand the general market value.

**Context Products:**
{context_str}
### Step 2: Analyze the Target Product
Next, carefully examine the description of the new product you need to price.

**Target Product:**
Description: {test_item_content}

### Step 3: Synthesize and Predict
Now, provide a step-by-step reasoning of how you will price the target product based on the context. Consider factors like brand, pack quantity, product category, special features, and size/capacity. Compare the target product to the context products. After your reasoning, provide the final predicted price on a new line, formatted as "Final Price: [price]".

**Reasoning:**

**Final Price:**
"""
    return prompt

def main():
    """Main function to run the RAG-based price prediction."""
    
    # --- 1. Load Data and Build Vector Store ---
    try:
        train_df = pd.read_csv(TRAIN_DATA_PATH)
        test_df = pd.read_csv(TEST_DATA_PATH)
    except FileNotFoundError as e:
        print(f"Error: {e}. Make sure your dataset files are in the 'dataset/' directory.")
        return

    # Get embedding dimension from the model
    embedding_dim = get_model_embedding_dimension(EMBEDDING_MODEL)

    # Keep only relevant columns and handle missing values
    train_df = train_df[['catalog_content', 'price']].dropna().reset_index(drop=True)
    
    vector_collection = build_or_load_vector_store(train_df, embedding_dim)

    # --- 2. Run Inference on Test Set ---
    predictions = []
    sample_ids = test_df['sample_id'].tolist()

    print(f"\nRunning RAG inference on {len(test_df)} test samples...")
    for _, test_row in tqdm(test_df.iterrows(), total=len(test_df), desc="Predicting Prices"):
        test_content = str(test_row['catalog_content']) if pd.notna(test_row['catalog_content']) else ""

        # a. Embed the test item
        test_embedding = np.array([get_embedding(test_content, EMBEDDING_MODEL, embedding_dim)], dtype='float32')

        # b. Retrieve similar items from the vector store
        retrieved = vector_collection.query(
            query_embeddings=test_embedding.tolist(),
            n_results=NUM_NEIGHBORS
        )
        
        # Reconstruct a DataFrame of similar items from the retrieved metadata
        similar_items_data = [{'catalog_content': doc, 'price': meta['price']} for doc, meta in zip(retrieved['documents'][0], retrieved['metadatas'][0])]
        similar_items_df = pd.DataFrame(similar_items_data)

        # c. Create the RAG prompt
        prompt = create_rag_prompt(test_content, similar_items_df) 

        # d. Generate the price prediction using the generator LLM
        try:
            response = ollama.generate(model=GENERATOR_MODEL, prompt=prompt)
            response_text = response['response'].strip()

            # Updated regex to specifically find the number after "Final Price:"
            # This makes parsing more robust against numbers appearing in the reasoning text.
            price_match = re.search(r"Final Price:\s*([0-9,]*\.?[0-9]+)", response_text, re.IGNORECASE)
            
            if price_match:
                # Remove commas from the price string before converting to float
                price_str = price_match.group(1).replace(',', '')
                price = float(price_str)
            else:
                # Fallback: if no float is found, use the average of retrieved prices
                if not similar_items_df.empty:
                    price = similar_items_df['price'].mean()
                else:
                    price = 0.0 # Ultimate fallback

        except Exception as e:
            print(f"Error during generation for sample {test_row['sample_id']}: {e}")
            price = 0.0 # Default price on error

        predictions.append(price)

    print("Inference complete.")

    # --- 3. Create and Save Output File ---
    output_df = pd.DataFrame({
        "sample_id": sample_ids,
        "price": predictions
    })

    # Ensure price is a positive float, as per requirements
    output_df['price'] = output_df['price'].abs()

    # Save to CSV
    output_df.to_csv(OUTPUT_CSV_PATH, index=False)

    print(f"\nOutput successfully saved to {OUTPUT_CSV_PATH}")
    print("Sample of the output file:")
    print(output_df.head())

if __name__ == "__main__":
    # Verify Ollama connection
    try:
        ollama.list()
        print("Successfully connected to Ollama.")
    except Exception as e:
        print("Could not connect to Ollama. Please ensure the Ollama application is running.")
        print(f"Error details: {e}")
    else:
        main()
