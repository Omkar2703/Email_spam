import joblib
from fastapi import FastAPI
from pydantic import BaseModel

# 1. Initialize the FastAPI app
app = FastAPI()

# 2. Load the saved vectorizer and model
# These files must be in the same directory as main.py
try:
    vectorizer = joblib.load('count_vectorizer.joblib')
    model = joblib.load('spam_model.joblib')
except FileNotFoundError:
    print("Error: Model or vectorizer files not found.")
    print("Please make sure 'count_vectorizer.joblib' and 'spam_model.joblib' are in the correct directory.")
    # In a real app, you might exit or handle this more gracefully
    vectorizer = None
    model = None

# 3. Define the request data structure
# This tells FastAPI to expect a JSON object with a key "text"
class Message(BaseModel):
    text: str

# 4. Create the prediction endpoint
@app.post("/predict")
def predict_spam(message: Message):
    """
    Predicts if a given message is spam or ham.
    """
    if not vectorizer or not model:
        return {"error": "Model not loaded. Check server logs."}

    # Get the text from the request
    text = message.text

    # Transform the text using the loaded vectorizer
    # Note: vectorizer.transform expects a list or iterable
    text_vector = vectorizer.transform([text])

    # Make the prediction
    prediction = model.predict(text_vector)

    # Interpret the prediction
    # 0 = ham, 1 = spam (based on your notebook)
    if prediction[0] == 1:
        label = "spam"
    else:
        label = "ham"

    # Return the result as JSON
    return {
        "text": text,
        "label": label,
        "prediction": int(prediction[0])
    }

# Optional: A simple root endpoint to check if the API is running
@app.get("/")
def read_root():
    return {"message": "Spam Detection API is running!"}