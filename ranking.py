import os
import re
import math
from collections import Counter

FOLDER = "documents"


def preprocess(text):
    return re.findall(r"[a-zA-Z]+", text.lower())


def calculate_tf(words):
    count = Counter(words)
    total = len(words)

    return {
        word: freq / total
        for word, freq in count.items()
    }


def calculate_idf(documents):
    N = len(documents)
    df = Counter()

    for document in documents:
        for word in set(document):
            df[word] += 1

    # Smoothed TF-IDF
    return {
        word: math.log10((N + 1) / (freq + 1)) + 1
        for word, freq in df.items()
    }


def calculate_tfidf(words, idf):
    tf = calculate_tf(words)

    return {
        word: tf[word] * idf.get(word, 0)
        for word in tf
    }


def cosine_similarity(v1, v2):

    words = set(v1) | set(v2)

    dot = sum(
        v1.get(word, 0) * v2.get(word, 0)
        for word in words
    )

    mag1 = math.sqrt(
        sum(value ** 2 for value in v1.values())
    )

    mag2 = math.sqrt(
        sum(value ** 2 for value in v2.values())
    )

    if mag1 == 0 or mag2 == 0:
        return 0

    return dot / (mag1 * mag2)


# Load documents
files = [
    file for file in os.listdir(FOLDER)
    if file.lower().endswith(".txt")
]

# Natural order: D1, D2, ... D10
files.sort(
    key=lambda x: int(re.search(r"\d+", x).group())
)

documents = []

for file in files:

    with open(
        os.path.join(FOLDER, file),
        "r",
        encoding="utf-8"
    ) as f:

        documents.append(
            preprocess(f.read())
        )


# Calculate IDF
idf = calculate_idf(documents)


# Create TF-IDF vectors
document_vectors = [
    calculate_tfidf(document, idf)
    for document in documents
]


# Get query
query = input("\nEnter your search query: ")

query_words = preprocess(query)

if not query_words:
    print("\nPlease enter a valid query.")
    exit()


# Create query vector
query_vector = calculate_tfidf(
    query_words,
    idf
)


# Calculate similarity internally
results = []

for i in range(len(documents)):

    score = cosine_similarity(
        query_vector,
        document_vectors[i]
    )

    results.append((i, score))


# Check for matching terms
if all(score == 0 for _, score in results):

    print("\nNo matching documents found.")

else:

    # Highest similarity first
    results.sort(
        key=lambda x: (-x[1], x[0])
    )

    print("\n" + "=" * 50)
    print("          DOCUMENT RANKING")
    print("=" * 50)

    print("\nQuery:", query)

    print("\nRank\tDocument")
    print("-" * 50)

    for rank, (index, score) in enumerate(results, 1):

        print(f"{rank}\t{files[index]}")