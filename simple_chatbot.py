# Import Hugging Face libraries for BlenderBot
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM

# Define the BlenderBot model to use
model_name = "facebook/blenderbot-400M-distill"

# Load the model and tokenizer once at startup
model = AutoModelForSeq2SeqLM.from_pretrained(model_name)
tokenizer = AutoTokenizer.from_pretrained(model_name)

# (Optional) Inspect pretrained vocabulary files (not needed for chatbot logic)
tokenizer.pretrained_vocab_files_map

# Initialize conversation history list to keep track of dialogue context
conversation_history = []

# Start an infinite loop for interactive chatbot
while True:
    # Prompt user for input
    input_text = input("You: ")

    # Exit condition if user types 'exit' or 'quit'
    if input_text.lower() in ['exit', 'quit']:
        print("Exiting the chatbot. Goodbye!")
        break
    
    # Build conversation history string (previous exchanges + new input)
    history_string = '\n'.join(conversation_history + [input_text])

    # Tokenize the input string for the model
    inputs = tokenizer(history_string, return_tensors='pt')
    # Debug: you could print inputs to see token IDs

    # Generate model response
    outputs = model.generate(**inputs)
    # Debug: you could print outputs to see raw token IDs

    # Decode model output into human-readable text
    response = tokenizer.decode(outputs[0], skip_special_tokens=True).strip()

    # Print chatbot response
    print(f"bot: {response}")

    # Update conversation history with user input and bot response
    conversation_history.append(input_text)
    conversation_history.append(response)
