import pandas as pd
import argparse
from datasets import Dataset

# Define the prompt structure for fine-tuning, based on the alpaca format.
# This template is based on the alpaca format, which is widely supported.
alpaca_prompt = """Below is an instruction that describes a task, paired with an input that provides further context. Write a response that appropriately completes the request.

### Instruction:
{}

### Input:
{}

### Response:
{}"""

# Define the prompt structure for inference. Note the missing 'output' part.
alpaca_prompt_inference = """Below is an instruction that describes a task, paired with an input that provides further context. Write a response that appropriately completes the request.

### Instruction:
{}

### Input:
{}

### Response:
"""

# This token is critical for training. It signals the end of a sequence,
# so the model knows when to stop generating text during inference.
# We will retrieve it from the tokenizer later, but we define its role here.
EOS_TOKEN = "<|end_of_text|>" # Placeholder, will be replaced by tokenizer.eos_token

def create_dataset(input_csv_path: str, output_csv_path: str) -> Dataset:
    """
    Reads a CSV file and converts it into a Hugging Face Dataset,
    ready for instruction fine-tuning.

    Args:
        input_csv_path: The path to the input CSV file.
        output_csv_path: The path to save the processed CSV file.

    Returns:
        A Hugging Face Dataset with 'instruction', 'input', and 'output' columns.
    """
    # Load the dataset from the CSV file using pandas
    df = pd.read_csv(input_csv_path)

    # The instruction is the same for all examples, as requested.
    instruction = "You are an expert e-commerce pricing analyst. Analyze the given product details and predict an accurate price in USD.\n\nKey Pricing Factors to Consider:\n1. **Brand Value**: Premium/luxury brands (Apple, Sony, Samsung, etc.) command 2-5x higher prices than generic or unknown brands. Mid-tier brands fall in between.\n\n2. **Pack Quantity (IPQ)**: If the product is sold in packs (Pack of 2, 4, 6, etc.), calculate per-unit price first, then multiply by pack quantity. A pack of 4 should cost approximately 4x a single item, with possible bulk discount of 5-15%.\n\n3. **Product Category**: Electronics, appliances, and branded items are generally higher priced than groceries, personal care, or household items.\n\n4. **Special Editions/Features**: Limited editions, premium versions, or products with \"Pro\", \"Plus\", \"Max\", \"Premium\" in the title typically cost 20-50% more than standard versions.\n\n5. **Size/Capacity**: Larger sizes or higher capacities (storage, volume, weight) increase price proportionally. A 1TB storage costs more than 256GB.\n\n6. **Material Quality**: Products made with premium materials (stainless steel, leather, organic) are priced higher than plastic or synthetic alternatives.\n\n7. **Specifications**: Higher technical specs (resolution, wattage, speed, count) indicate higher prices.\n\nAnalyze the product description carefully, identify all relevant factors, and predict a realistic market price. Output only the numerical price value as a float (e.g., 69.420)."

    # Create lists to hold the structured data
    instructions = []
    inputs = []
    outputs = []

    # Iterate over each row in the DataFrame
    for _, row in df.iterrows():
        # Ensure content is a string and handle potential NaN values to prevent errors.
        catalog_content = str(row['catalog_content']) if pd.notna(row['catalog_content']) else ""
        price = row['price']

        # The input only contains the catalog content, ignoring the image link.
        input_text = catalog_content

        # The target for the model to predict is the price.
        # We convert it to a string as the model's output is text.
        output_text = str(price)

        instructions.append(instruction)
        inputs.append(input_text)
        outputs.append(output_text)

    # Create a new DataFrame from the processed lists
    processed_df = pd.DataFrame({
        "instruction": instructions,
        "input": inputs,
        "output": outputs
    })

    # Save the preprocessed data to a new CSV file as requested
    processed_df.to_csv(output_csv_path, index=False)

    # Convert the pandas DataFrame into a Hugging Face Dataset object
    dataset = Dataset.from_pandas(processed_df)
    return dataset

def create_test_dataset(input_csv_path: str, output_csv_path: str):
    """
    Reads a test CSV file, creates prompts for inference, and saves them to a CSV.

    Args:
        input_csv_path: The path to the input test CSV file.
        output_csv_path: The path to save the processed test CSV file.
    """
    # Load the dataset from the CSV file using pandas
    df = pd.read_csv(input_csv_path)

    # The instruction is the same for all examples, as used in training.
    instruction = "You are an expert e-commerce pricing analyst. Analyze the given product details and predict an accurate price in USD.\n\nKey Pricing Factors to Consider:\n1. **Brand Value**: Premium/luxury brands (Apple, Sony, Samsung, etc.) command 2-5x higher prices than generic or unknown brands. Mid-tier brands fall in between.\n\n2. **Pack Quantity (IPQ)**: If the product is sold in packs (Pack of 2, 4, 6, etc.), calculate per-unit price first, then multiply by pack quantity. A pack of 4 should cost approximately 4x a single item, with possible bulk discount of 5-15%.\n\n3. **Product Category**: Electronics, appliances, and branded items are generally higher priced than groceries, personal care, or household items.\n\n4. **Special Editions/Features**: Limited editions, premium versions, or products with \"Pro\", \"Plus\", \"Max\", \"Premium\" in the title typically cost 20-50% more than standard versions.\n\n5. **Size/Capacity**: Larger sizes or higher capacities (storage, volume, weight) increase price proportionally. A 1TB storage costs more than 256GB.\n\n6. **Material Quality**: Products made with premium materials (stainless steel, leather, organic) are priced higher than plastic or synthetic alternatives.\n\n7. **Specifications**: Higher technical specs (resolution, wattage, speed, count) indicate higher prices.\n\nAnalyze the product description carefully, identify all relevant factors, and predict a realistic market price. Output only the numerical price value as a float (e.g., 69.420)."

    prompts = []
    sample_ids = df['sample_id'].tolist()

    # Iterate over each row in the DataFrame
    for _, row in df.iterrows():
        # Ensure content is a string and handle potential NaN values.
        catalog_content = str(row['catalog_content']) if pd.notna(row['catalog_content']) else ""
        
        # Format the prompt for inference (without the answer).
        prompt = alpaca_prompt_inference.format(instruction, catalog_content)
        prompts.append(prompt)

    # Create a new DataFrame with sample_id and the formatted prompt
    prompt_df = pd.DataFrame({
        "sample_id": sample_ids,
        "prompt": prompts
    })
    
    # Save the preprocessed test data to a new CSV file
    prompt_df.to_csv(output_csv_path, index=False)
    print(f"Test prompts successfully created and saved to {output_csv_path}")

    return prompt_df

# In your notebook, you will first define the tokenizer and then EOS_TOKEN
# EOS_TOKEN = tokenizer.eos_token

def formatting_prompts_func(examples):
    """
    This function takes a batch of examples from the dataset and formats them
    into a single text string for each example, according to the alpaca_prompt template.
    This is the final format that the model will see during training.
    """
    instructions = examples["instruction"]
    inputs = examples["input"]
    outputs = examples["output"]
    texts = []
    for instruction, input_text, output in zip(instructions, inputs, outputs):
        # Format the prompt with the instruction, input, and output.
        # It's crucial to add the EOS_TOKEN at the end. Otherwise, during generation,
        # the model might not know when to stop.
        text = alpaca_prompt.format(instruction, input_text, output) + EOS_TOKEN
        texts.append(text)
    return {"text": texts}

def main():
    """Main function to run the data preparation script."""
    #parser = argparse.ArgumentParser(description="Prepare data for instruction fine-tuning.")
    '''parser.add_argument(
        "dataset/train.csv",
        type=str,
        required=True,
        help="Path to the input CSV file."
    )
    #parser.add_argument(
        "dataset/preped_train.csv",
        type=str,
        default="prepared_data.csv",
        help="Path to save the prepared CSV file."
    )
    args = parser.parse_args()
'''
    # Example usage:
    # Prepare the training data
    #create_dataset("dataset/train.csv", "dataset/preped_train.csv")
    
    # Prepare the test data for inference
    create_test_dataset("dataset/test.csv", "dataset/preped_test.csv")

if __name__ == "__main__":
    main()
