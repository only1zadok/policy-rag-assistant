### this is just a text file for command line

Use these from the project root /Users/Zadok/Desktop/projects/RAG1.

Start the FastAPI demo server:

.venv/bin/uvicorn src.rag_app.demo_api:app --host 127.0.0.1 --port 8000

Start it with auto-reload during development:

.venv/bin/uvicorn src.rag_app.demo_api:app --host 127.0.0.1 --port 8000 --reload
Stop the server in the current terminal:

Ctrl + C
If port 8000 is already in use, find the process:

lsof -n -P -iTCP:8000 -sTCP:LISTEN
Then stop it by PID:

kill <PID>
Quick health check after starting:

curl http://127.0.0.1:8000/health
Open the app in the browser:

http://127.0.0.1:8000

###
