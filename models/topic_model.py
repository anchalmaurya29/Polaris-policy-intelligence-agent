from sklearn.decomposition import LatentDirichletAllocation
from sklearn.feature_extraction.text import CountVectorizer

class TopicEngine:
    def __init__(self, n_topics=3):
        self.vectorizer = CountVectorizer(stop_words="english", max_features=5000)
        self.lda = LatentDirichletAllocation(n_components=n_topics, random_state=42)

    def fit(self, texts):
        X = self.vectorizer.fit_transform(texts)
        self.lda.fit(X)
        self.feature_names = self.vectorizer.get_feature_names_out()

    def get_topics(self, n_words=8):
        topics = []
        for topic in self.lda.components_:
            top_words = [self.feature_names[i] for i in topic.argsort()[:-n_words - 1:-1]]
            topics.append(top_words)
        return topics