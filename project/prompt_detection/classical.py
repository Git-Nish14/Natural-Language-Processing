"""Training-only TF-IDF or averaged Word2Vec representations."""

import re

from .common import stable_hash


def tokenize(text):
    return re.findall(r"\w+|[^\w\s]", text.casefold(), flags=re.UNICODE)


class MeanWord2Vec:
    """A fitted training vocabulary; unseen documents receive zero vectors."""

    def __init__(self, config):
        self.config = config
        self.model = None

    def fit(self, texts, labels=None):
        from gensim.models import Word2Vec

        if self.config.get("pooling", "mean") != "mean":
            raise ValueError("Only mean Word2Vec pooling is implemented.")
        if self.config.get("out_of_vocabulary", "zero_vector") != "zero_vector":
            raise ValueError("Only the zero-vector out-of-vocabulary policy is implemented.")
        keys = ["vector_size", "window", "min_count", "epochs", "seed", "workers"]
        settings = {key: self.config[key] for key in keys}
        if settings["workers"] != 1:
            raise ValueError("Use workers=1 for reproducible Word2Vec runs.")
        self.model = Word2Vec(sentences=[tokenize(text) for text in texts], hashfxn=stable_hash, **settings)
        if not len(self.model.wv):
            raise ValueError("Empty Word2Vec vocabulary. Review min_count and training text.")
        return self

    def transform(self, texts):
        import numpy as np

        if self.model is None:
            raise ValueError("Word2Vec has not been fitted.")
        result = np.zeros((len(texts), self.config["vector_size"]), dtype=np.float32)
        for index, text in enumerate(texts):
            known = [self.model.wv[token] for token in tokenize(text) if token in self.model.wv]
            if known:
                result[index] = np.mean(known, axis=0)
        return result

    def fit_transform(self, texts, labels=None):
        return self.fit(texts, labels).transform(texts)


def fit(model_name, training, config):
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import StandardScaler

    classifier = LogisticRegression(random_state=config["seed"], **config["classifier"])
    if model_name == "tfidf":
        vector = config["vectorizer"]
        representation = TfidfVectorizer(ngram_range=(vector["ngram_min"], vector["ngram_max"]),
                                        min_df=vector["min_df"], max_features=vector["max_features"],
                                        lowercase=vector["lowercase"])
        steps = [("tfidf", representation), ("classifier", classifier)]
    else:
        steps = [("word2vec", MeanWord2Vec(config)), ("scaler", StandardScaler()), ("classifier", classifier)]
    model = Pipeline(steps)
    model.fit([row["text"] for row in training], [row["label"] for row in training])
    return model
