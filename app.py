from flask import Flask, request, render_template, jsonify
import os
from kb_chroma import KnowledgeBase, generate_answer
import markdown

app = Flask(__name__)

# Load knowledge base once
kb = KnowledgeBase()

# Home page
@app.route("/")
def index():
    return render_template("index.html")




# Search endpoint (now returns rendered Markdown)
@app.route("/ask", methods=["POST"])
def ask():
    data = request.json
    query = data.get("question", "")
    if not query:
        return jsonify({"error": "No question provided"}), 400
    # Retrieve relevant chunks
    context = kb.search(query, k=5)
    # Build prompt
    prompt = (
        "You are an automotive expert.\n\n"
        "Context:\n" + "\n\n".join(context) + "\n---\n"
        f"Question: {query}\nAnswer in same language:"
    )
    answer = generate_answer(prompt)
    # Render the answer as Markdown -> HTML
    answer_html = markdown.markdown(answer, extensions=['tables'])
    return jsonify({"answer": answer_html})

if __name__ == "__main__":
    # Allow host/port from env for flexibility
    host = os.getenv("FLASK_HOST", "0.0.0.0")
    port = int(os.getenv("FLASK_PORT", "5000"))
    app.run(host=host, port=port)
