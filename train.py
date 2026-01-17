import pandas as pd
import pickle
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB


output_file = 'spam-model.bin'
test_size = 0.2
random_state = 1

print("Loading data...")

df = pd.read_csv('spam.csv', encoding='latin-1')


df = df[['v1', 'v2']]
df.columns = ['status', 'text']
df['status'] = df['status'].map({'ham': 0, 'spam': 1})
df['text'] = df['text'].fillna('')
df = df.dropna(subset=['status'])

#
#  Split Data

df_train, df_test = train_test_split(df, test_size=test_size, random_state=random_state)
y_train = df_train['status']


print("Training the best model (Naive Bayes)...")

# Initialize Vectorizer
tfidf = TfidfVectorizer(stop_words='english')
X_train = tfidf.fit_transform(df_train['text'])

# Initialize and Train Model
model = MultinomialNB()
model.fit(X_train, y_train)

# Save to File
print(f"Saving model to {output_file}...")
with open(output_file, 'wb') as f_out:
    pickle.dump((tfidf, model), f_out)

print("Model is ready for production.")
