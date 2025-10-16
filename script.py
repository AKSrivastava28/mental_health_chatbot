from transformers import AutoModelForCausalLM, AutoTokenizer
import torch
import os

# --- Configuration ---
LOCAL_MODEL_PATH = "final_model" 

# --- Load Model and Tokenizer ---
print("Loading custom fine-tuned model for chat...")
tokenizer = AutoTokenizer.from_pretrained(LOCAL_MODEL_PATH)
model = AutoModelForCausalLM.from_pretrained(LOCAL_MODEL_PATH)

# Set device to CPU
device = torch.device("cpu")
model.to(device)

# --- Chat History Management ---
chat_history_ids = None
chat_history_len = 0 # Track history length for mask calculation
model_name = "Pandora"

print(f"--- {model_name} (Therapeutic Bot) Ready ---")
print("Start the conversation. Type 'quit' to exit.")

while True:
    user_input = input("You: ")
    if user_input.lower() in ['quit', 'exit', 'bye']:
        print(f"Bot: Goodbye! Have a great day.")
        break

    # 1. Encode the new user input
    encoded_input = tokenizer(
        user_input + tokenizer.eos_token, 
        return_tensors='pt',
    ).to(device)
    
    new_user_input_ids = encoded_input['input_ids']
    
    # Calculate the length of the new user input
    new_input_len = new_user_input_ids.shape[-1]
    
    # 2. Append new input tokens to the chat history
    if chat_history_ids is not None:
        # Concatenate history and new input
        bot_input_ids = torch.cat([chat_history_ids, new_user_input_ids], dim=-1)
    else:
        bot_input_ids = new_user_input_ids


    # 3. Generate a response
    
    # FIX: Min length is crucial for preventing the empty response bug
    min_generated_length = bot_input_ids.shape[-1] + 20 
    
    # FIX: Attention mask construction is simplified for DialoGPT's style
    # Create a mask of ones equal to the current total input length
    attention_mask = torch.ones(bot_input_ids.shape, dtype=torch.long, device=device)
    
    # Generate the full conversation sequence
    chat_history_ids = model.generate(
        bot_input_ids,
        attention_mask=attention_mask, # Passes the mask (silences the warning)
        max_length=1000,
        min_length=min_generated_length,  
        pad_token_id=tokenizer.eos_token_id,
        do_sample=True,                   
        top_k=50,                         
        top_p=0.95,                       
        temperature=0.75                  
    )
    
    # 4. Decode the latest bot-only reply
    # The response is the part of the tensor *after* the initial bot_input_ids
    reply = tokenizer.decode(
        chat_history_ids[:, bot_input_ids.shape[-1]:][0], 
        skip_special_tokens=True
    )
    print("Bot:", reply)