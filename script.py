from transformers import AutoModelForCausalLM, AutoTokenizer
import torch
import os
# --- Configuration & Constants ---
LOCAL_MODEL_PATH = "final_model"
MAX_NEW_TOKENS = 80           # Maximum new tokens to generate per response
MIN_NEW_TOKENS = 3            # Minimum tokens to generate (avoid empty responses)
MAX_HISTORY_TOKENS = 512      # Maximum total context size to maintain
TEMPERATURE = 0.6             # Lower = safer replies
TOP_P = 0.92                  # Nucleus sampling threshold
TOP_K = 50                    # Top K sampling threshold

# --- Load Model and Tokenizer ---
print("Loading custom fine-tuned model for chat...")
tokenizer = AutoTokenizer.from_pretrained(LOCAL_MODEL_PATH)
model = AutoModelForCausalLM.from_pretrained(LOCAL_MODEL_PATH)

# Ensure tokenizer has pad token; if not, fall back to eos
if tokenizer.pad_token is None:
    if tokenizer.eos_token is not None:
        tokenizer.pad_token = tokenizer.eos_token
    else:
        tokenizer.add_special_tokens({"pad_token": "[PAD]"})
        model.resize_token_embeddings(len(tokenizer))

# Device handling
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
if device.type == "cuda":
    print("Using GPU for inference")
model.to(device)

# --- Chat History Management ---
chat_history_ids = None
chat_history_mask = None
model_name = "Pandora"

def trim_history(ids, mask, max_tokens):
    """Trim history tensors to the last `max_tokens` tokens."""
    if ids is None:
        return None, None
    if ids.shape[-1] > max_tokens:
        return ids[:, -max_tokens:], mask[:, -max_tokens:]
    return ids, mask

print(f"\n=== {model_name} (Therapeutic Bot) ===")
print("Model loaded from:", LOCAL_MODEL_PATH)
print("Start the conversation. Type 'quit' to exit.")

while True:
    user_input = input("You: ")
    if user_input.strip() == "":
        print("Please type something or 'quit' to exit.")
        continue
    if user_input.lower() in ['quit', 'exit', 'bye']:
        print(f"{model_name}: Goodbye — take care.")
        break

    # Encode user input, include eos token to separate turns
    encoded = tokenizer(user_input + tokenizer.eos_token, return_tensors='pt', truncation=True, max_length=MAX_HISTORY_TOKENS)
    new_ids = encoded['input_ids'].to(device)
    new_mask = torch.ones_like(new_ids, device=device)

    # Trim existing history so we leave room for the new input
    allowed_history = MAX_HISTORY_TOKENS - new_ids.shape[-1]
    chat_history_ids, chat_history_mask = trim_history(chat_history_ids, chat_history_mask, allowed_history)

    if chat_history_ids is not None:
        bot_input_ids = torch.cat([chat_history_ids, new_ids], dim=-1)
        bot_attention_mask = torch.cat([chat_history_mask, new_mask], dim=-1)
    else:
        bot_input_ids = new_ids
        bot_attention_mask = new_mask

    # Generation: try twice if model returns empty
    reply = None
    for attempt in range(2):
        try:
            outputs = model.generate(
                bot_input_ids,
                attention_mask=bot_attention_mask,
                max_new_tokens=MAX_NEW_TOKENS,
                min_new_tokens=MIN_NEW_TOKENS,
                do_sample=True,
                top_k=TOP_K,
                top_p=TOP_P,
                temperature=TEMPERATURE,
                no_repeat_ngram_size=3,
                repetition_penalty=1.15,
                pad_token_id=tokenizer.pad_token_id,
                eos_token_id=tokenizer.eos_token_id
            )

            # outputs is the full context (history + generated). Update history.
            chat_history_ids = outputs
            chat_history_mask = torch.ones_like(chat_history_ids, device=device)

            # extract only the newly generated tokens
            gen_tokens = outputs[:, bot_input_ids.shape[-1]:]
            if gen_tokens.numel() == 0:
                # empty generation — retry with adjusted params
                if attempt == 0:
                    # try again (second attempt may produce tokens)
                    continue
                else:
                    reply = "I'm sorry — I didn't get that. Could you rephrase?"
            else:
                reply = tokenizer.decode(gen_tokens[0], skip_special_tokens=True).strip()
                if not reply:
                    reply = "(I couldn't form a response — please try rephrasing.)"
            break
        except Exception as e:
            print("Generation error:", str(e))
            reply = "(An error occurred generating the response.)"
            chat_history_ids = None
            chat_history_mask = None
            break

    print(f"{model_name}: {reply}")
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

    
    # --- Generation Constraints (THE FIX) ---
    
    # 1. Set MINIMUM length to force only 5 new tokens (make it concise)
    min_generated_length = bot_input_ids.shape[-1] + 5 
    
    # 2. Create mask and set max length
    attention_mask = torch.ones(bot_input_ids.shape, dtype=torch.long, device=device)
    max_total_length = bot_input_ids.shape[-1] + 60 # Allow max 60 new tokens (short reply)

    
    # 3. Generate the response
    chat_history_ids = model.generate(
        bot_input_ids,
        attention_mask=attention_mask, 
        max_length=max_total_length,
        min_length=min_generated_length,  
        pad_token_id=tokenizer.eos_token_id,
        
        # --- Extreme Tuning for Stability ---
        do_sample=True,                   # Keep sampling
        top_k=5,                          # Reduce vocabulary pool to the TOP 5 most probable tokens
        top_p=0.70,                       # Severely narrow the choice pool for high confidence
        temperature=0.5,                  # Minimize randomness (safer, more predictable replies)
        no_repeat_ngram_size=3            # Prevents repeating 3-word phrases (fights verbosity)
    )
    
    # 4. Decode the latest bot-only reply
    reply = tokenizer.decode(
        chat_history_ids[:, bot_input_ids.shape[-1]:][0], 
        skip_special_tokens=True
    )
    print("Bot:", reply)