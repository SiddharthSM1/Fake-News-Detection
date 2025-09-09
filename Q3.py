import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import PassiveAggressiveClassifier
from sklearn.metrics import accuracy_score

true = pd.read_csv("True.csv")
fake = pd.read_csv("Fake.csv")

true['label'] = 'REAL'
fake['label'] = 'FAKE'

data = pd.concat([true, fake])
data = data[['title', 'label']]

X_train, X_test, y_train, y_test = train_test_split(data['title'], data['label'], test_size=0.2, random_state=7)

vectorizer = TfidfVectorizer(stop_words='english', max_df=0.7)
tfidf_train = vectorizer.fit_transform(X_train)
tfidf_test = vectorizer.transform(X_test)

model = PassiveAggressiveClassifier(max_iter=50)
model.fit(tfidf_train, y_train)

y_pred = model.predict(tfidf_test)
score = accuracy_score(y_test, y_pred)
print(f"Model Accuracy: {round(score * 100, 2)}%")

print("\nType a news headline to check if it's real or fake:")
user_input = input("Headline: ")

user_input_tfidf = vectorizer.transform([user_input])
prediction = model.predict(user_input_tfidf)

print(f"\nThis news is likely to be: {prediction[0]}")
