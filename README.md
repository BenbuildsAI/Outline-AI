# Outline — local project AI

Double-click `Start.command`, leave the terminal open, and visit http://127.0.0.1:8765.

The dark HTML interface is served by `server.py`, which loads your existing cached Llama 3.2 3B Instruct 4-bit model through your existing MLX environment. No API key, Codex tokens, demo mode, or scripted replies. The server uses offline model loading and binds only to 127.0.0.1. Stop it with Ctrl+C.

New project starts a fresh chat. Conversations are saved in browser storage; Export conversation downloads Markdown. Previous demo conversations are not sent to the model. The latest 17 messages are sent, with older turns trimmed further when needed to keep input under 6,000 tokens. Very long messages are rejected. Responses are capped at 1,200 tokens and streamed live as the model generates them.

All application files stay in this folder. The existing model cache and Python environment remain at their original locations. The app does not create subfolders. Browser exports use your browser’s configured downloads location.

## Terminal interface

Double-click `Start Terminal.command`. It connects to the same model server and starts it automatically if needed. The HTML app remains available. Responses stream live.

Use `/help`, `/new`, `/chats`, `/open ID`, `/delete`, `/save`, `/plan`, and `/quit`. Chats save automatically as `chat-ID.json` in this folder. `/delete` asks for confirmation and deletes the current terminal chat plus its exports. Terminal and browser conversations are stored separately. No extra folders are created. Closing the terminal client leaves the model server available to the HTML app.

Use × beside a chat, or Delete chat in the header, to remove it. Undo restores the most recently deleted chat until you reload the page or delete another chat.
