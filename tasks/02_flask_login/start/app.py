"""A tiny Flask app for a fictional notes service.

Deliberately small but not empty: the agent has to read this file to discover the
existing conventions (where routes live, how errors are shaped, that `USERS` is
the credential store) rather than inventing its own.
"""

from flask import Flask, jsonify, request

app = Flask(__name__)
app.config["SECRET_KEY"] = "dev-only-not-a-real-secret"

# The user store. In a real app this would be a database with hashed passwords;
# for this exercise a dict is enough.
USERS = {
    "alice": "wonderland",
    "bob": "builder",
}

# Notes, keyed by id. Seeded so GET /notes returns something interesting.
NOTES = {
    1: {"id": 1, "owner": "alice", "text": "buy milk"},
    2: {"id": 2, "owner": "bob", "text": "fix the sink"},
}


def error(message, status):
    """Every error response in this app has the same shape.

    Keeping one helper means the JSON contract stays consistent, and it is the
    convention a new route is expected to follow.
    """
    return jsonify({"error": message}), status


@app.get("/health")
def health():
    return jsonify({"status": "ok"})


@app.get("/notes")
def list_notes():
    return jsonify({"notes": list(NOTES.values())})


@app.get("/notes/<int:note_id>")
def get_note(note_id):
    note = NOTES.get(note_id)
    if note is None:
        return error("note not found", 404)
    return jsonify(note)


@app.post("/notes")
def create_note():
    payload = request.get_json(silent=True) or {}
    text = payload.get("text")
    owner = payload.get("owner")
    if not text or not owner:
        return error("text and owner are required", 400)
    note_id = max(NOTES) + 1 if NOTES else 1
    NOTES[note_id] = {"id": note_id, "owner": owner, "text": text}
    return jsonify(NOTES[note_id]), 201


if __name__ == "__main__":
    app.run(debug=True)
