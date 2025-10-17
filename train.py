from transformers import AutoModelForCausalLM, AutoTokenizer, Trainer, TrainingArguments
from datasets import Dataset
import torch
import pandas as pd
import os

# --- Configuration ---
MODEL_NAME = "microsoft/DialoGPT-medium"
OUTPUT_DIR = "./dialogpt_mental_health_finetuned_v2" # New output directory
CSV_FILE = "train.csv" # New data source

# --- 1. Load Model and Tokenizer ---
print("Loading model and tokenizer...")
# Note: Use_safetensors=True is often added for robustness
tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME, use_safetensors=True)
model = AutoModelForCausalLM.from_pretrained(MODEL_NAME, use_safetensors=True)

# Set the pad_token to eos_token (essential for DialoGPT, a GPT2 variant)
tokenizer.pad_token = tokenizer.eos_token
model.config.pad_token_id = tokenizer.eos_token_id


# --- 2. Data Preprocessing Function (UPDATED FOR CSV) ---

def create_conversational_dataset(csv_file, tokenizer):
    """
    Loads the CSV file and converts Context/Response pairs into DialoGPT-compatible strings.
    """
    df = pd.read_csv(csv_file)
    dialogue_list = []
    
    # Iterate through each row and format as a single conversation turn
    for _, row in df.iterrows():
        context = str(row['Context']).strip()
        response = str(row['Response']).strip()
        
        # Format: User_Input <|endoftext|> Bot_Response <|endoftext|>
        dialogue_turn = f"{context} {tokenizer.eos_token} {response} {tokenizer.eos_token}"
        dialogue_list.append(dialogue_turn)

    # Convert the list of dialogue turns into a Hugging Face Dataset
    df_formatted = pd.DataFrame({'text': dialogue_list})
    return Dataset.from_pandas(df_formatted)

# --- 3. Tokenization and Formatting ---

def tokenize_function(examples):
    """Tokenizes the prepared dialogue strings for Causal Language Modeling (CLM)."""
    tokenized_output = tokenizer(
        examples['text'],
        truncation=True,
        max_length=512,  # Max context length
        padding="max_length"
    )
    # In CLM, the labels are the input_ids themselves (the model predicts the next token)
    tokenized_output["labels"] = tokenized_output["input_ids"].copy()
    return tokenized_output

# Create and tokenize the dataset
raw_dataset = create_conversational_dataset(CSV_FILE, tokenizer)
print(f"Total conversational turns created: {len(raw_dataset)}")

tokenized_dataset = raw_dataset.map(
    tokenize_function, 
    batched=True, 
    remove_columns=raw_dataset.column_names # Remove the original 'text' column
)

# --- 4. Define Training Arguments and Trainer ---

# Check for CUDA (GPU) availability
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model.to(device)

print(f"Training on device: {device}")

training_args = TrainingArguments(
    output_dir=OUTPUT_DIR,
    num_train_epochs=3,                # Still using 3 epochs
    per_device_train_batch_size=2,     
    gradient_accumulation_steps=8,     
    logging_dir='./logs',
    logging_steps=50,
    save_strategy="epoch",
    learning_rate=5e-5,
    fp16=torch.cuda.is_available(),    
    remove_unused_columns=False,
    report_to="none"
)

trainer = Trainer(
    model=model,
    args=training_args,
    train_dataset=tokenized_dataset,
)

# --- 5. Start Training ---
print("Starting fine-tuning... This should be much faster on Colab GPU.")
trainer.train()

# --- 6. Save the Fine-Tuned Model ---
final_output_path = os.path.join(OUTPUT_DIR, "final_model")
model.save_pretrained(final_output_path)
tokenizer.save_pretrained(final_output_path)

print(f"Fine-tuning complete. Model saved to: {final_output_path}")