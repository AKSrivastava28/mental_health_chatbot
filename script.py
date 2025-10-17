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
    
    # 2. Append new input tokens to the chat history
    if chat_history_ids is not None:
        # Concatenate history and new input
        bot_input_ids = torch.cat([chat_history_ids, new_user_input_ids], dim=-1)
    else:
        bot_input_ids = new_user_input_ids


    # --- Generation Parameters ---
    
    # FIX 1: Set minimum length to prevent immediate EOS generation (the 'empty reply' bug).
    # We now force it to generate at least 10 new tokens, reducing repetition.
    min_generated_length = bot_input_ids.shape[-1] + 10 
    
    # FIX 2: Create a mask of ones. This is simplified and correctly sized for the input.
    attention_mask = torch.ones(bot_input_ids.shape, dtype=torch.long, device=device)
    
    
 # 3. Generate the response (Make the model less creative and shorter)
    
    # Min length: Force only 5 new tokens (make it concise)
    min_generated_length = bot_input_ids.shape[-1] + 5 
    
    chat_history_ids = model.generate(
        bot_input_ids,
        attention_mask=attention_mask, 
        max_length=bot_input_ids.shape[-1] + 60, # Limit TOTAL length to input + 60 tokens
        min_length=min_generated_length,  
        pad_token_id=tokenizer.eos_token_id,
        
        # --- MOST IMPORTANT FIXES FOR WANDERING ---
        do_sample=True,                   # Keep sampling
        top_k=0,                          # Disable Top-K sampling (lets Top-P take over)
        top_p=0.70,                       # EXTREMELY LOWERS creativity (was 0.95)
        temperature=0.5,                  # EXTREMELY LOWERS randomness (was 0.75)
        no_repeat_ngram_size=3            
    )
    # 4. Decode the latest bot-only reply
    reply = tokenizer.decode(
        chat_history_ids[:, bot_input_ids.shape[-1]:][0], 
        skip_special_tokens=True
    )
    print("Bot:", reply)