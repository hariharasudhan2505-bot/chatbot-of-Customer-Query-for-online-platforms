import nltk
import random
import string

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# Download NLTK package
nltk.download('punkt')

# Training data (Customer Queries)
questions = [
    "How can I track my order",
    "Where is my package",
    "How to return a product",
    "I want refund",
    "How to cancel my order",
    "What are the payment methods",
    "Do you provide cash on delivery",
    "How to contact customer support",
    "What is the delivery time",
    "How to change my password"
]

# Responses
answers = [
    "You can track your order using the tracking link in your email.",
    "Your package status can be checked in the Orders section.",
    "You can return the product within 7 days after delivery.",
    "Refund will be processed within 5-7 working days.",
    "Go to My Orders and click Cancel Order.",
    "We support UPI, Debit Card, Credit Card and Net Banking.",
    "Yes, Cash on Delivery is available for selected locations.",
    "You can contact support at support@example.com.",
    "Delivery usually takes 3-5 business days.",
    "Go to Settings and select Change Password."
]

# Text preprocessing function
def preprocess(text):
    text = text.lower()
    text = ''.join([char for char in text if char not in string.punctuation])
    return text

# Preprocess questions
processed_questions = [preprocess(q) for q in questions]

# Convert text into numerical vectors
vectorizer = TfidfVectorizer()
X = vectorizer.fit_transform(processed_questions)

# Chatbot function
def chatbot(user_input):
    user_input = preprocess(user_input)

    # Convert user input into vector
    user_vector = vectorizer.transform([user_input])

    # Find similarity
    similarity = cosine_similarity(user_vector, X)

    # Get best match index
    index = similarity.argmax()

    # Confidence score
    score = similarity[0][index]

    if score > 0.3:
        return answers[index]
    else:
        return "Sorry, I could not understand your query."

# Main chatbot loop
print("===== Customer Support Chatbot =====")
print("Type 'exit' to stop\n")

while True:
    user = input("You: ")

    if user.lower() == "exit":
        print("Chatbot: Thank you for visiting!")
        break

    response = chatbot(user)
    print("Chatbot:", response)