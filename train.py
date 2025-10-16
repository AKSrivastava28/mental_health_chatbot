from transformers import AutoModelForCausalLM, AutoTokenizer, Trainer, TrainingArguments
from datasets import Dataset
import torch
import pandas as pd
import json
import os
import random

# --- Configuration ---
MODEL_NAME = "microsoft/DialoGPT-medium"
OUTPUT_DIR = "./dialogpt_mental_health_finetuned"
JSON_FILE = "intents.json"

# --- 1. Load Model and Tokenizer ---
print("Loading model and tokenizer...")
tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
model = AutoModelForCausalLM.from_pretrained(MODEL_NAME)

# Set the pad_token to eos_token for DialoGPT (GPT2-based models)
tokenizer.pad_token = tokenizer.eos_token
model.config.pad_token_id = tokenizer.eos_token_id


# --- 2. Data Preprocessing Function ---

def create_conversational_dataset(json_file, tokenizer):
    """
    Parses the intents JSON and converts it into DialoGPT-compatible dialogue strings.
    Format: "Pattern 1 <|endoftext|> Response 1 <|endoftext|> Pattern 2 <|endoftext|> Response 2 <|endoftext|>"
    """
    with open(json_file, 'r', encoding='utf-8') as f:
        intents_data = json.load(f)

    dialogue_list = []

    # Iterate through each intent
    for intent in intents_data['intents']:
        patterns = intent['patterns']
        responses = intent['responses']

        # Create a "dialogue" by pairing a pattern with a randomly chosen response
        # This forms a single "turn" (User -> Bot) for training
        for pattern in patterns:
            if pattern.strip():  # Skip empty patterns, but keep multi-turn context
                response = random.choice(responses) # Pick a random response for variety

                # Format: User_Input <|endoftext|> Bot_Response <|endoftext|>
                dialogue_turn = f"{pattern.strip()} {tokenizer.eos_token} {response.strip()} {tokenizer.eos_token}"
                dialogue_list.append(dialogue_turn)

    # Convert the list of dialogue turns into a DataFrame
    df = pd.DataFrame({'text': dialogue_list})
    return Dataset.from_pandas(df)

# --- 3. Tokenization and Formatting ---

def tokenize_function(examples):
    """Tokenizes the prepared dialogue strings for Causal Language Modeling (CLM)."""
    tokenized_output = tokenizer(
        examples['text'],
        truncation=True,
        max_length=512,  # A good max length for DialoGPT-medium fine-tuning
        padding="max_length"
    )

    # In CLM, the labels are the input_ids themselves (the model predicts the next token)
    tokenized_output["labels"] = tokenized_output["input_ids"].copy()
    return tokenized_output

# Create and tokenize the dataset
raw_dataset = create_conversational_dataset(JSON_FILE, tokenizer)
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
    num_train_epochs=3,
    per_device_train_batch_size=2,
    gradient_accumulation_steps=8,
    logging_dir='./logs',
    logging_steps=50,
    save_strategy="epoch",
    learning_rate=5e-5,
    fp16=torch.cuda.is_available(),
    remove_unused_columns=False,
    report_to="none"  # <-- This disables the W&B prompt
)

trainer = Trainer(
    model=model,
    args=training_args,
    train_dataset=tokenized_dataset,
)

# --- 5. Start Training ---
print("Starting fine-tuning... This may take a while.")
trainer.train()

# --- 6. Save the Fine-Tuned Model ---
final_output_path = os.path.join(OUTPUT_DIR, "final_model")
model.save_pretrained(final_output_path)
tokenizer.save_pretrained(final_output_path)

print(f"Fine-tuning complete. Model saved to: {final_output_path}")