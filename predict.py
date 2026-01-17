
import pickle
from flask import Flask, request, jsonify

# Define the model file path
model_file = 'spam-model.bin'

# Load the Model and Vectorizer

with open(model_file, 'rb') as f_in:
    tfidf, model = pickle.load(f_in)

# Create the Flask App
app = Flask('spam-prediction')

@app.route('/predict', methods=['POST'])
def predict():
    # Get the message from the user (expected JSON: {"text": "message content"})
    data = request.get_json()
    message_text = data['text']
    
    # Transform the text (using the loaded vectorizer)
    # The vectorizer expects a list, so we wrap the text in []
    X = tfidf.transform([message_text])
    
    # Make Prediction
    y_pred = model.predict(X)[0]            # 0 or 1
    y_prob = model.predict_proba(X)[0, 1]   # Probability (e.g., 0.95)

    # Prepare the response
    result = {
        'spam_probability': float(y_prob),
        'is_spam': bool(y_pred == 1)
    }

    return jsonify(result)

if __name__ == "__main__":
    # Run the app locally on port 9696
    app.run(debug=True, host='0.0.0.0', port=9696)