"""Semantic search CLI — YOUR part of the project lives here.

Usage:

    python3 search.py                              # interactive demo mode
    python3 search.py "training a new puppy"       # one-shot query
    python3 search.py --top 3 "what should I bake"

Two functions are left for you to implement: cosine_similarity() and
embed_text(). They are the mathematical heart of semantic search — the
rest of the file (and vectors.py) is plumbing around them.

Check your work with:  python3 -m unittest test_search.py -v
"""

import argparse
import math
from collections import defaultdict
from vectors import build_word_vectors, load_documents, tokenize


def cosine_similarity(vec_a, vec_b):
    """Return the cosine similarity between two sparse vectors.

    Vectors are dicts mapping word -> weight, e.g. {"dog": 1.2, "park": 0.7}.
    A missing key means that dimension is 0.

    Cosine similarity measures the ANGLE between two vectors, ignoring
    their lengths — perfect for text, where a long document shouldn't
    beat a short one just by being long:

        cos(a, b) = (a . b) / (||a|| * ||b||)

    Where:
      - a . b  is the dot product: sum of a[k] * b[k] over every key k
        that appears in BOTH dicts (anything else contributes 0).
      - ||a||  is the length (magnitude) of a:
        sqrt of the sum of every value in a, squared.

    Edge case: if either vector is empty (or all zeros), there is no
    angle to measure — return 0.0 instead of dividing by zero.

    Hints:
      - iterate over the SMALLER dict for the dot product
      - math.sqrt is your friend (import math)
      - expected range here is 0.0 (unrelated) to 1.0 (identical
        direction); you never get negatives because PPMI weights are >= 0
    """
    mag = magnitude(vec_a) * magnitude(vec_b)

    if len(vec_a) == 0 or len(vec_b) == 0 or mag == 0:
        return 0.0

    # Dot product

    if len(vec_a) > len(vec_b): # Python allows for var switching this easy according to claude
        vec_a, vec_b = vec_b, vec_a

    product = 0 # could pull out into separate function if i really wanted to 
    for word, val in vec_a.items(): # vec_a is really like a map[string]float64
        if word in vec_b:
            product += val * vec_b[word]


    return product / mag

def magnitude(vec):
    return math.sqrt(sum(v * v for v in vec.values()))

def embed_text(text, word_vectors):
    """Turn a piece of text into ONE sparse vector.

    Strategy — the classic "average of word vectors":
      1. tokenize(text) to get the words.
      2. Look up each word in word_vectors; SKIP words we've never seen
         (a query word that isn't in the corpus has no vector).
      3. Sum the vectors key-by-key, then divide every value by the
         number of words that were found — an element-wise average.
      4. If NO words were found, return an empty dict {} — the search
         loop and cosine_similarity both treat that as "no match".

    Why averaging works: each word vector points toward that word's
    meaning, so the average points toward the overall topic of the text.
    (It's crude — word order is lost — but surprisingly effective, and
    real systems used exactly this before transformer models.)

    Hint: collections.defaultdict(float) makes the summing loop tidy.
    """

    total = defaultdict(float) # an easy way to initialize a dict in python
    found = 0
    for word in tokenize(text):          # for _, word := range words
        vec = word_vectors.get(word)         # vec, ok := wordVectors[word]
        if vec is None:                      # if !ok { continue }
            continue
        found += 1                           # found++
        for k, v in vec.items():             # for k, v := range vec
            total[k] += v                    # total[k] += v
    
    return {k: v / found for k, v in total.items()} # fancy way of getting all of the averages within a dict for each value

def search(query, documents, word_vectors, top_k=5):
    """Rank documents by similarity to the query. (Provided — read me!)"""
    query_vec = embed_text(query, word_vectors)
    results = []
    for doc in documents:
        doc_vec = embed_text(doc["title"] + " " + doc["text"], word_vectors)
        score = cosine_similarity(query_vec, doc_vec)
        results.append((score, doc))
    results.sort(key=lambda pair: -pair[0])
    return results[:top_k]


def print_results(query, results):
    if not results or results[0][0] == 0.0:
        print("No matches — none of the query words appear in the corpus.")
        return

    print(f'Top {len(results)} results for: "{query}"\n')
    for score, doc in results:
        print(f"  {score:.3f}  [{doc['id']:>2}] {doc['title']}")
        print(f"         {doc['text']}\n")


def interactive(documents, word_vectors, top_k):
    """Demo mode: build the index once, then answer queries in a loop."""
    print(f"Indexed {len(documents)} documents. Ask me anything!")
    print("(empty line or 'q' to quit)")
    while True:
        try:
            query = input("\nsearch> ").strip()
        except (EOFError, KeyboardInterrupt):  # Ctrl+D / Ctrl+C exit cleanly
            print()
            return
        if query in ("", "q", "quit", "exit"):
            return
        print()
        print_results(query, search(query, documents, word_vectors, top_k=top_k))


def main():
    parser = argparse.ArgumentParser(description="Semantic search over documents.json")
    parser.add_argument("query", nargs="?", help="what to search for (omit for interactive demo mode)")
    parser.add_argument("--top", type=int, default=5, help="number of results")
    parser.add_argument("--corpus", help="only search docs whose source file matches (e.g. ts, mtg, documents)")
    args = parser.parse_args()

    documents = load_documents()
    # Word vectors always train on the FULL corpus — more text, smarter
    # vectors. --corpus only narrows which documents we search.
    word_vectors = build_word_vectors(documents)

    if args.corpus:
        documents = [d for d in documents if args.corpus in d["source"]]
        if not documents:
            print(f'No corpus file matches "{args.corpus}".')
            return

    if args.query is None:
        interactive(documents, word_vectors, args.top)
        return

    results = search(args.query, documents, word_vectors, top_k=args.top)
    print_results(args.query, results)


if __name__ == "__main__":
    main()
