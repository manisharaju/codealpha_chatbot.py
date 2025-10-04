import nltk
from nltk.stem import WordNetLemmatizer
import json
import random
import numpy as np
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.linear_model import LogisticRegression

# Load intents
with open('intents.json') as file:
    data = json.load(file)

lemmatizer = WordNetLemmatizer()
corpus = []
tags = []
responses = {}

for intent in data['intents']:
    for pattern in intent['patterns']:
        corpus.append(pattern)
        tags.append(intent['tag'])
    responses[intent['tag']] = intent['responses']

# Preprocess
vectorizer = CountVectorizer(tokenizer=nltk.word_tokenize)
X = vectorizer.fit_transform(corpus)
y = tags

# Train model
model = LogisticRegression()
model.fit(X, y)

# Chat function
def chatbot_response(msg):
    msg_vec = vectorizer.transform([msg])
    tag = model.predict(msg_vec)[0]
    return random.choice(responses[tag])

# Run chatbot
print("ChatBot is ready! Type 'quit' to exit.")
while True:
    user_input = input("You: ")
    if user_input.lower() == 'quit':
        break
    print("Bot:", chatbot_response(user_input))