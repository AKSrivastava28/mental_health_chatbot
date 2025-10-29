import streamlit as st
from transformers import AutoModelForCausalLM, AutoTokenizer
import torch

# --- Page Configuration ---
st.set_page_config(
    page_title="Pandora - Therapeutic Bot",
    page_icon="💭",
    layout="centered"
)

# --- Configuration & Constants ---
LOCAL_MODEL_PATH = "final_model"
MAX_NEW_TOKENS = 60
MIN_NEW_TOKENS = 5
MAX_HISTORY_TOKENS = 512
TEMPERATURE = 0.5
TOP_P = 0.70
TOP_K = 5

# --- Initialize Session State ---
if 'chat_history' not in st.session_state:
    st.session_state.chat_history = []
if 'chat_history_ids' not in st.session_state:
    st.session_state.chat_history_ids = None
if 'model_loaded' not in st.session_state:
    st.session_state.model_loaded = False

# --- Load Model Function ---
@st.cache_resource
def load_model():
    """Load the model and tokenizer (cached)"""
    try:
        tokenizer = AutoTokenizer.from_pretrained(LOCAL_MODEL_PATH)
        model = AutoModelForCausalLM.from_pretrained(LOCAL_MODEL_PATH)
        
        # Set pad token
        if tokenizer.pad_token is None:
            if tokenizer.eos_token is not None:
                tokenizer.pad_token = tokenizer.eos_token
            else:
                tokenizer.add_special_tokens({"pad_token": "[PAD]"})
                model.resize_token_embeddings(len(tokenizer))
        
        # Device handling
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        model.to(device)
        
        return model, tokenizer, device
    except Exception as e:
        st.error(f"Error loading model: {str(e)}")
        return None, None, None

# --- Generate Response Function ---
def generate_response(user_input, model, tokenizer, device):
    """Generate bot response using the model"""
    try:
        # Encode new user input
        encoded_input = tokenizer(
            user_input + tokenizer.eos_token,
            return_tensors='pt',
        ).to(device)
        
        new_user_input_ids = encoded_input['input_ids']
        
        # Append to chat history
        if st.session_state.chat_history_ids is not None:
            bot_input_ids = torch.cat([st.session_state.chat_history_ids, new_user_input_ids], dim=-1)
            
            # Trim history if too long
            if bot_input_ids.shape[-1] > MAX_HISTORY_TOKENS:
                bot_input_ids = bot_input_ids[:, -MAX_HISTORY_TOKENS:]
        else:
            bot_input_ids = new_user_input_ids
        
        # Generate response
        attention_mask = torch.ones(bot_input_ids.shape, dtype=torch.long, device=device)
        min_generated_length = bot_input_ids.shape[-1] + MIN_NEW_TOKENS
        max_total_length = bot_input_ids.shape[-1] + MAX_NEW_TOKENS
        
        chat_history_ids = model.generate(
            bot_input_ids,
            attention_mask=attention_mask,
            max_length=max_total_length,
            min_length=min_generated_length,
            pad_token_id=tokenizer.eos_token_id,
            do_sample=True,
            top_k=TOP_K,
            top_p=TOP_P,
            temperature=TEMPERATURE,
            no_repeat_ngram_size=3,
            repetition_penalty=1.15
        )
        
        # Update session state
        st.session_state.chat_history_ids = chat_history_ids
        
        # Decode response
        reply = tokenizer.decode(
            chat_history_ids[:, bot_input_ids.shape[-1]:][0],
            skip_special_tokens=True
        )
        
        return reply.strip()
    
    except Exception as e:
        return f"I apologize, but I encountered an error: {str(e)}"

# --- UI Layout ---
st.title("💭 Pandora")
st.markdown("*Your Therapeutic AI Companion*")
st.markdown("---")

# Load model with spinner
if not st.session_state.model_loaded:
    with st.spinner("Loading Pandora... Please wait..."):
        model, tokenizer, device = load_model()
        if model is not None:
            st.session_state.model_loaded = True
            st.session_state.model = model
            st.session_state.tokenizer = tokenizer
            st.session_state.device = device
            st.success("✅ Pandora is ready to chat!")
        else:
            st.error("❌ Failed to load the model. Please check the model path.")
            st.stop()

# Sidebar with info and controls
with st.sidebar:
    st.header("About Pandora")
    st.write("Pandora is a therapeutic chatbot designed to provide supportive conversations.")
    
    st.markdown("---")
    st.subheader("Settings")
    st.write(f"🔧 Model: {LOCAL_MODEL_PATH}")
    st.write(f"🖥️ Device: {st.session_state.device.type.upper()}")
    
    st.markdown("---")
    if st.button("🗑️ Clear Chat History"):
        st.session_state.chat_history = []
        st.session_state.chat_history_ids = None
        st.rerun()
    
    st.markdown("---")
    st.caption("💡 Tip: Type naturally and be honest about your feelings.")

# Display chat history
chat_container = st.container()
with chat_container:
    for message in st.session_state.chat_history:
        if message["role"] == "user":
            with st.chat_message("user", avatar="👤"):
                st.write(message["content"])
        else:
            with st.chat_message("assistant", avatar="💭"):
                st.write(message["content"])

# Chat input
user_input = st.chat_input("Type your message here...")

if user_input:
    # Add user message to history
    st.session_state.chat_history.append({"role": "user", "content": user_input})
    
    # Display user message
    with st.chat_message("user", avatar="👤"):
        st.write(user_input)
    
    # Generate and display bot response
    with st.chat_message("assistant", avatar="💭"):
        with st.spinner("Pandora is thinking..."):
            bot_response = generate_response(
                user_input,
                st.session_state.model,
                st.session_state.tokenizer,
                st.session_state.device
            )
        st.write(bot_response)
    
    # Add bot response to history
    st.session_state.chat_history.append({"role": "assistant", "content": bot_response})

# Footer
st.markdown("---")
st.caption("⚠️ Disclaimer: Pandora is an AI chatbot and not a replacement for professional mental health care.")