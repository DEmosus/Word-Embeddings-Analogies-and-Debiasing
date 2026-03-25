"""
Word2Vec Skip-Gram implementation using TensorFlow 2 and Keras.
Modernized for TF2 eager execution, with PEP8 compliance and comments.
"""

import collections
import os
import urllib.request
import zipfile

import numpy as np
import tensorflow as tf
from tensorflow.keras.layers import Dense, Embedding, Input, Reshape
from tensorflow.keras.models import Model
from tensorflow.keras.preprocessing.sequence import skipgrams

# ----------------------------
# Hyperparameters
# ----------------------------
WINDOW_SIZE = 3
VECTOR_DIM = 300
EPOCHS = 1000
VOCABULARY_SIZE = 10000

VALID_SIZE = 16  # Random set of words to evaluate similarity on
VALID_WINDOW = 100  # Only pick dev samples in the head of the distribution
VALID_EXAMPLES = np.random.choice(VALID_WINDOW, VALID_SIZE, replace=False)


# ----------------------------
# Utility Functions
# ----------------------------
def maybe_download(filename: str, url: str, expected_bytes: int) -> str:
    """
    Download a file if not present, and verify its size.
    """
    if not os.path.exists(filename):
        filename, _ = urllib.request.urlretrieve(url + filename, filename)
    statinfo = os.stat(filename)
    if statinfo.st_size == expected_bytes:
        print("Found and verified", filename)
    else:
        raise Exception(f"Failed to verify {filename}.")
    return filename


def read_data(filename: str) -> list[str]:
    """
    Extract the first file enclosed in a zip file as a list of words.
    """
    with zipfile.ZipFile(filename) as f:
        data = f.read(f.namelist()[0]).decode("utf-8").split()
    return data


def build_dataset(words: list[str], n_words: int):
    """
    Process raw inputs into a dataset.
    """
    count = [["UNK", -1]]
    count.extend(collections.Counter(words).most_common(n_words - 1))
    dictionary = {word: idx for idx, (word, _) in enumerate(count)}

    data = []
    unk_count = 0
    for word in words:
        index = dictionary.get(word, 0)  # 0 is 'UNK'
        if index == 0:
            unk_count += 1
        data.append(index)

    count[0][1] = unk_count
    reversed_dictionary = dict(zip(dictionary.values(), dictionary.keys()))
    return data, count, dictionary, reversed_dictionary


def collect_data(vocabulary_size: int = VOCABULARY_SIZE):
    """
    Download and prepare dataset.
    """
    url = "http://mattmahoney.net/dc/"
    filename = maybe_download("text8.zip", url, 31344016)
    vocabulary = read_data(filename)
    print("Sample words:", vocabulary[:7])
    data, count, dictionary, reverse_dictionary = build_dataset(
        vocabulary, vocabulary_size
    )
    del vocabulary  # Free memory
    return data, count, dictionary, reverse_dictionary


# ----------------------------
# Similarity Callback
# ----------------------------
class SimilarityCallback:
    """
    Callback to evaluate similarity between words during training.
    """

    def __init__(self, reverse_dictionary, validation_model, vocab_size):
        self.reverse_dictionary = reverse_dictionary
        self.validation_model = validation_model
        self.vocab_size = vocab_size

    def run_sim(self):
        for i in range(VALID_SIZE):
            valid_word = self.reverse_dictionary[VALID_EXAMPLES[i]]
            top_k = 8
            sim = self._get_sim(VALID_EXAMPLES[i])
            nearest = (-sim).argsort()[1 : top_k + 1]
            log_str = f"Nearest to {valid_word}:"
            for k in range(top_k):
                close_word = self.reverse_dictionary[nearest[k]]
                log_str += f" {close_word},"
            print(log_str)

    def _get_sim(self, valid_word_idx: int) -> np.ndarray:
        sim = np.zeros((self.vocab_size,))
        in_arr1 = np.array([[valid_word_idx]])
        in_arr2 = np.zeros((1,))
        for i in range(self.vocab_size):
            in_arr2[0] = i
            out = self.validation_model.predict_on_batch([in_arr1, in_arr2])
            sim[i] = out
        return sim


# ----------------------------
# GloVe Utilities
# ----------------------------
def read_glove_vecs(glove_file: str):
    """
    Load GloVe vectors from file.
    """
    words = set()
    word_to_vec_map = {}
    with open(glove_file, "r", encoding="utf-8") as f:
        for line in f:
            tokens = line.strip().split()
            curr_word = tokens[0]
            words.add(curr_word)
            word_to_vec_map[curr_word] = np.array(tokens[1:], dtype=np.float64)
    return words, word_to_vec_map


# ----------------------------
# Math Helpers
# ----------------------------
def relu(x: np.ndarray) -> np.ndarray:
    """Compute ReLU."""
    return np.maximum(0, x)


def initialize_parameters(vocab_size: int, n_h: int) -> dict:
    """
    Initialize parameters for a simple neural network.
    """
    np.random.seed(3)
    parameters = {
        "W1": np.random.randn(n_h, vocab_size) / np.sqrt(vocab_size),
        "b1": np.zeros((n_h, 1)),
        "W2": np.random.randn(vocab_size, n_h) / np.sqrt(n_h),
        "b2": np.zeros((vocab_size, 1)),
    }
    return parameters


def softmax(x: np.ndarray) -> np.ndarray:
    """Compute softmax values for each set of scores in x."""
    e_x = np.exp(x - np.max(x))
    return e_x / e_x.sum()
