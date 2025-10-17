mental_health_chatbot
======================

Short description
-----------------

This repository contains a small project for fine-tuning a DialoGPT-style conversational model on a set of mental-health oriented intents and running a local chat interface. It includes:

- `train.py` — prepares data from `intents.json`, fine-tunes `microsoft/DialoGPT-medium`, and saves a local `final_model`.
- `train.py` — prepares data from `train.csv`, fine-tunes `microsoft/DialoGPT-medium`, and saves a local `final_model`.
- `script.py` — a lightweight interactive chat runner that loads the fine-tuned model from `final_model/` and provides a REPL-style chat.
- `intents.json` — the conversational data (intents, patterns, and responses) used for fine-tuning.
- `final_model/` — (not tracked) directory where the trained model artifacts live.

Quick start
-----------

1. Create and activate a Python virtual environment (recommended):

```powershell
python -m venv venv
.\venv\Scripts\Activate.ps1
```

2. Install dependencies (example):

```powershell
pip install -r requirements.txt
# If you don't have a requirements.txt, install at least:
pip install transformers datasets torch pandas
```

3. Fine-tune the model (optional):

```powershell
python train.py
```

This will read `train.csv`, create training examples, fine-tune DialoGPT-medium and write the final model to `./dialogpt_mental_health_finetuned/final_model`.

4. Run the chat script (after you have a model in `final_model`):

```powershell
python script.py
```

Type messages at the `You:` prompt. To exit, type `quit`, `exit` or `bye`.

Example `train.csv` format
--------------------------

This project uses `train.csv` as the training source. A minimal, recommended CSV layout is two columns: `input` and `response` (headers included). Example:

```csv
input,response
"hi","Hello — how can I help?"
"I'm anxious","Try a grounding exercise: 5-4-3-2-1."
"I feel nervous","Breathe slowly: 4 in, 4 hold, 4 out."
```

When `train.py` processes `train.csv` it should create paired conversational examples (prompt -> reply) and tokenize them for causal language model fine-tuning.

Git and large files
-------------------

- Do not commit your virtual environment or large model files. Add a `.gitignore` with at least:

```
venv/
final_model/
__pycache__/
*.pyc
.env
```

- If you already initialized git but haven't committed, use:

```powershell
git add .gitignore README.md train.py script.py train.csv
git commit -m "Initial commit"
git branch -M main
git remote add origin <your-repo-url>
git push -u origin main
```

Troubleshooting
---------------

- If the chat sometimes returns no reply:
	- Ensure `script.py` sets `tokenizer.pad_token` (or uses `eos_token`) and constructs `attention_mask` for the full concatenated input.
	- Trim chat history if you hit the model's max context window.

- If training fails with token/embedding size mismatch:
	- Make sure you call `tokenizer.add_special_tokens(...)` before `model.resize_token_embeddings(len(tokenizer))` when adding new special tokens.

- If `git push` fails with "src refspec main does not match any":
	- Create an initial commit first: `git add` and `git commit -m "Initial commit"`, then `git branch -M main` and `git push -u origin main`.

	- If the remote already contains commits (for example you created the repository on GitHub with a README), fetch and rebase before pushing:

```powershell
git fetch origin
git pull --rebase origin main
git push -u origin main
```

	- If the remote rejects the push as non-fast-forward and you are sure you want to overwrite the remote, you can force-push (use with caution):

```powershell
git push -u origin main --force
```

Contact / next steps
--------------------

If you'd like, I can:

- create a proper `.gitignore` file for you,
- commit the README and set up the initial git commit/push,
- or modify `script.py` and `train.py` with the robust fixes (attention masks, history trimming, tokenizer pad token) I suggested earlier.

License
-------
This repository doesn't include a license file. Add one if you plan to share the code publicly.
