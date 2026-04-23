# Import necessary libraries
from flask import Flask, request, jsonify, render_template
import json
from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

# Initialize Flask application
app = Flask(__name__)

# Define the Hugging Face model name (BlenderBot)
model_name = "facebook/blenderbot-400M-distill"

# Load the tokenizer and model once at startup (efficient for reuse)
tokenizer = AutoTokenizer.from_pretrained(model_name)
model = AutoModelForSeq2SeqLM.from_pretrained(model_name)

# Ensure padding token is set (BlenderBot requires EOS token as pad)
tokenizer.pad_token = tokenizer.eos_token

# Store conversation history to maintain context across turns
conversation_history = []

# Route for the homepage (renders index.html template)
@app.route('/')
def index():
    return render_template('index.html')

# Route for chatbot API endpoint (handles POST requests)
@app.route('/chatbot', methods=['POST'])
def handle_prompt():
    # Get JSON data from client request
    data = request.json
    input_text = data['prompt']

    # Build conversation history string (previous exchanges + new user input)
    history = '\n'.join(conversation_history)
    full_input = history + ("\n" if history else "") + f"User: {input_text}"

    # Tokenize input for the model
    inputs = tokenizer(full_input, return_tensors='pt')

    # Generate response using BlenderBot
    # - max_new_tokens: limits response length
    # - do_sample: enables sampling for more varied answers
    # - top_p: nucleus sampling (controls diversity)
    # - num_beams: beam search (set to 1 for speed)
    # - use_cache: disabled to avoid caching issues with Seq2Seq
    outputs = model.generate(
        **inputs,
        max_new_tokens=50,
        do_sample=True,
        top_p=0.9,
        num_beams=1,
        use_cache=False
    )

    # Decode model output into readable text
    response = tokenizer.decode(outputs[0], skip_special_tokens=True)

    # Update conversation history with user input and AI response
    conversation_history.append(f"User: {input_text}")
    conversation_history.append(f"AI: {response}")

    # Return response as JSON to client
    return jsonify({"response": response})

# Run the Flask app in debug mode (auto-reloads on code changes)
if __name__ == '__main__':
    app.run(debug=True)
