import pandas as pd
import nltk
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer
from nltk.tokenize import word_tokenize
from nltk import pos_tag
import re
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.cluster import DBSCAN
from sklearn.decomposition import PCA  
from sklearn.metrics import silhouette_score
import matplotlib.pyplot as plt

lemmatizer = WordNetLemmatizer()

# Load Data
data = pd.read_csv('Data1.csv')

def extract_adjectives(text):
    tokens = word_tokenize(text)  
    tagged_tokens = pos_tag(tokens)  
    adjectives = [word for word, pos in tagged_tokens if pos == 'JJ']
    return adjectives


corpus = []
stop_words = set(stopwords.words("english")) - {'not', 'never', 'no'}  
for i in range(data.shape[0]):
    cleaned_text = re.sub('[^a-zA-Z\']', ' ', data.loc[i, 'reviews.title']).lower()
    
    words = cleaned_text.split()

    review = [lemmatizer.lemmatize(word) for word in words if word not in stop_words]
    data.loc[i, 'reviews.title'] = ' '.join(extract_adjectives(' '.join(review)))
    corpus.append(data.loc[i, 'reviews.title'])


tfidf_vectorizer = TfidfVectorizer(stop_words='english', max_features=5000)
X_tfidf = tfidf_vectorizer.fit_transform(corpus)


pca = PCA(n_components=2, random_state=42)
reduced_data = pca.fit_transform(X_tfidf.toarray())


dbscan = DBSCAN(eps=0.5, min_samples=5)
dbscan_labels = dbscan.fit_predict(X_tfidf)


data['cluster'] = dbscan_labels
print(data['cluster'])


silhouette_avg = silhouette_score(X_tfidf, dbscan_labels)
print("Silhouette Score:", silhouette_avg)

plt.figure(figsize=(8, 6))
plt.scatter(reduced_data[:, 0], reduced_data[:, 1], c=dbscan_labels, cmap='viridis', s=10)  # DBSCAN labels
plt.colorbar(label='Cluster')
plt.title("Scatter Plot of Clusters (PCA) with DBSCAN")
plt.xlabel("PCA Dimension 1")
plt.ylabel("PCA Dimension 2")
plt.show()
