# Outline 

Outline, a practical project planning assistant. designed to help you develop your project by providing guidance on planning, organizing, and managing your work.

<img width="1298" height="826" alt="Screenshot 2026-12-11 at 10 04 52 PM" src="https://github.com/user-attachments/assets/523e781f-5256-4883-a1f1-3c984efe0e18" />


Please note: To be able to run Outline-html, You will need the following:
1. Python 3.12
```bash 
curl -LsSf https://astral.sh/uv/install.sh | sh
source "$HOME/.local/bin/env"
uv python install 3.12
```
2.  Apple Silicon MLX (This allows Outline to run locally on your Macs GPU)
```bash 
uv venv mlx-env --python 3.12
source mlx-env/bin/activate
uv pip install mlx==0.29.3 mlx-lm==0.29.1 transformers==4.57.6
```
3.  Llama 3.2
```bash 
python -c "from huggingface_hub import snapshot_download; snapshot_download('mlx-community/Llama-3.2-3B-Instruct-4bit', revision='7f0dc925e0d0afb0322d96f9255cfddf2ba5636e')"
```
4.   You will also need the "server.py" and "index-html" for this program.


## Notes:
1. Outline is not a coding agent. It is built to plan out your projects into steps, check programs for bugs, and gather info for your projects. Maybe in the future it will have the ability to help code.
<img width="1889" height="802" alt="Screenshot 2026-12-19 at 1 09 31 PM" src="https://github.com/user-attachments/assets/d4241211-ac6f-4de4-b060-4dd2ecc23bef" />

2. Server.py will start running when you log into your Mac (Sorry for those on Linux and Windows) and will turn off when you log out of your Mac. This is so when you open the HTML, it starts automatically.

3. This project is still in development, with several bugs and issue's that need to be worked out, along with further testing, and a build it data base.
