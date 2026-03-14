# Install required package
# pip install gensim

# Import libraries
from gensim.models import Word2Vec
from gensim.parsing.preprocessing import STOPWORDS

# Step 1: Read data from text file
file_path = "cricket.txt"

with open(file_path, "r", encoding="utf-8") as file:
    corpus = file.readlines()

print("Original Sentences:")
print(corpus)


# Step 2: Tokenize sentences
statements_listt = [sentence.split() for sentence in corpus]
print("\nAfter Tokenization:")
print(statements_listt)


# Step 3: Remove stopwords
documents = [[word.lower() for word in doc if word.lower() not in STOPWORDS] for doc in statements_listt]

print("\nCleaned Documents (Stopwords Removed):")
print(documents)


# Step 4: Train Word2Vec model
model = Word2Vec(documents, vector_size=5, window=3, min_count=1)


# Step 5: Word vectors
vector1 = model.wv['playing']
vector2 = model.wv['winning']
vector3 = model.wv['defending']

print("\nVector for 'playing':", vector1)
print("Vector for 'winning':", vector2)
print("Vector for 'defending':", vector3)

# Step 6: Vector calculations
sum_vector = vector1 + vector2
diff_vector = vector1 - vector3

print("\nSum Vector (playing + winning):", sum_vector)
print("Difference Vector (wining - defending):", diff_vector)


# Step 7: Cosine similarity
similarity = model.wv.similarity('playing', 'winning')

print("\nCosine Similarity between 'playing' and 'winning':", similarity)


# Step 8: Most similar words
similar_words = model.wv.most_similar('tournament', topn=5)

print("\n Top 3 Similar Words for 'tournament':")
print(similar_words)


# Step 9: Analogy example
analogy_vector = model.wv['playing'] - model.wv['winning']

most_similar = model.wv.most_similar(positive=[analogy_vector], topn=1)

print("\nAnalogy Result (wining - defending):")
print(most_similar)