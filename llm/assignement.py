
# Install required packages
# pip install gensim
# Import required libraries

from gensim.models import Word2Vec
from gensim.parsing.preprocessing import STOPWORDS

# Step 1: Define corpus
corpus = [
      " Stay updated with the ICC T20 World Cup 2026 winning full and updated results.",
        " Follow every T20 World Cup matchs outcome from crickets biggest global tournament.", 
        "The T20 World Cup  results page brings you complete coverage of all matches",
        " offering real-time updates, detailed  playing scorecards, ball-by-ball commentary and match summaries. ",
        "If you ve missed playing  a game or want to relive the action, the T20 ",
        " World Cup 2026 full results will come to your rescue playing.",
         " You can easily track the T20 World Cup 2026 Full Results at News18.com.",
         "  Also, fans can follow their winning favourite defending T20 World Cup 2026 teams and analyse overall performance throughout the tournament. "
           ]

# Step 2: Tokenize and remove stopwords
statements_listt = [sentence.split() for sentence in corpus]
print("after split statements_listt:",statements_listt)
documents = [[word for word in doc if word not in STOPWORDS] for doc in statements_listt]

# Show the cleaned documents
print("Cleaned Documents:")
print(documents)

# Step 3: Train the Word2Vec model
model = Word2Vec(documents, vector_size=5, window=3, min_count=1)

# Step 4: Vector operations
vector1 = model.wv['playing']
vector2 = model.wv['winning']
print("\nVector for 'playing':", vector1)
print("Vector for 'winning':", vector2)

sum_vector = vector1 + vector2
diff_vector = vector1 - vector2

print("\nSum vector (playing + winning):", sum_vector)
print("Difference vector (playing - winning):", diff_vector)

# Step 5: Cosine similarity
similarity = model.wv.similarity('playing', 'winning')
print(f"\nCosine Similarity between 'playing' and 'winning': {similarity}")

# Step 6: Most similar words
similar_words = model.wv.most_similar('playing', topn=5)
print("\nMost Similar words to 'playing':", similar_words)

# Step 7: Analogy example
analogy_vector = model.wv['playing'] - model.wv['winning'] 
most_similar = model.wv.most_similar(positive=[analogy_vector], topn=1)
print("\nAnalogy Result (playing -winning):", most_similar)