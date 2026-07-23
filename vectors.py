"""Build word vectors from a corpus using only the standard library.

The big idea (the "distributional hypothesis"):

    Words that appear in similar CONTEXTS have similar MEANINGS.

"puppy" and "dog" both show up near words like "training", "leash",
"park", and "treats" — so if we describe each word by *what it appears
next to*, their descriptions end up looking alike. That description is
our word vector.

This is the same idea underneath word2vec and modern embedding models;
they just learn the vectors with neural networks instead of counting.

Pipeline in this module:

    documents -> tokenize -> co-occurrence counts -> PPMI weighting
                                                        |
                                                        v
                                            {word: {context_word: weight}}

Vectors are stored as sparse dicts ({context_word: weight}) rather than
long lists of floats — most entries would be zero anyway, and dicts make
the math in search.py easy to write by hand.
"""

import json
import math
import re
from collections import Counter, defaultdict

# How many words on each side of a word count as its "context".
WINDOW = 3

# Very common words carry almost no meaning of their own ("the", "and"),
# so we drop them before counting. Real systems use bigger lists or
# smarter weighting, but a small hand-rolled set is fine here.
STOPWORDS = {
    "a", "an", "the", "and", "or", "but", "so", "of", "to", "in", "on",
    "at", "by", "for", "with", "from", "as", "into", "over", "after",
    "before", "between", "is", "are", "was", "were", "be", "been", "am",
    "it", "its", "this", "that", "these", "those", "he", "she", "they",
    "we", "you", "i", "my", "our", "your", "his", "her", "their",
    "will", "would", "can", "could", "may", "might", "do", "does", "did",
    "not", "no", "yes", "if", "then", "than", "when", "while", "until",
    "up", "down", "out", "off", "very", "just", "still", "ever", "every",
    "one", "two", "three", "first", "back", "more", "most", "each",
    "let", "lets", "get", "gets", "has", "have", "had", "keep", "kept",
}


def tokenize(text):
    """Lowercase, split into words, drop stopwords, strip simple plurals.

    Returns a list of tokens, e.g. "The dogs bark!" -> ["dog", "bark"].

    The plural-stripping is a deliberately crude "stemmer": without it,
    a query for "planets" can't match documents that say "planet",
    because the vectors are keyed by exact strings. Real systems use
    proper stemmers or subword tokenization for the same reason.
    """
    tokens = []
    for w in re.findall(r"[a-z']+", text.lower()):
        if w in STOPWORDS:
            continue
        if len(w) > 3 and w.endswith("s") and not w.endswith("ss"):
            w = w[:-1]
        tokens.append(w)
    return tokens


def build_cooccurrence(token_lists, window=WINDOW):
    """Count how often each word appears near each other word.

    For every word in every document, look `window` positions left and
    right and count each neighbor. Returns:

        {word: Counter({neighbor_word: count, ...}), ...}
    """
    counts = defaultdict(Counter)
    for tokens in token_lists:
        for i, word in enumerate(tokens):
            lo = max(0, i - window)
            hi = min(len(tokens), i + window + 1)
            for j in range(lo, hi):
                if j != i:
                    counts[word][tokens[j]] += 1
    return counts


def ppmi_weight(cooc):
    """Re-weight raw co-occurrence counts with Positive PMI.

    Raw counts have a flaw: frequent words co-occur with *everything*,
    which makes every vector look vaguely similar. PMI (pointwise mutual
    information) fixes this by asking "do these two words appear together
    MORE than chance would predict?"

        pmi(w, c) = log( P(w, c) / (P(w) * P(c)) )

    Positive PMI keeps only pmi > 0 — pairs that are genuinely
    associated — which also keeps the vectors sparse.
    """
    word_totals = {w: sum(ctx.values()) for w, ctx in cooc.items()}
    context_totals = Counter()
    for ctx in cooc.values():
        context_totals.update(ctx)
    grand_total = sum(word_totals.values())

    vectors = {}
    for word, ctx in cooc.items():
        vec = {}
        for context_word, count in ctx.items():
            expected = word_totals[word] * context_totals[context_word]
            pmi = math.log(count * grand_total / expected)
            if pmi > 0:
                vec[context_word] = pmi
        if vec:
            vectors[word] = vec
    return vectors


def build_word_vectors(documents):
    """Corpus in, word vectors out.

    `documents` is a list of dicts with a "text" key (see documents.json).
    Returns {word: {context_word: weight}} for every non-stopword in the
    corpus.
    """
    token_lists = [tokenize(doc["text"] + " " + doc["title"]) for doc in documents]
    cooc = build_cooccurrence(token_lists)
    return ppmi_weight(cooc)


CORPUS_FILES = ("documents.json", "ts_document.json", "mtg_document.json")


def load_documents(paths=CORPUS_FILES):
    """Load and merge every corpus file into one document list.

    Each document gets a "source" field naming the file it came from,
    so searches can be scoped to one corpus (see --corpus in search.py).
    """
    documents = []
    for path in paths:
        with open(path, encoding="utf-8") as f:
            docs = json.load(f)
        for doc in docs:
            doc["source"] = path
        documents.extend(docs)
    return documents


if __name__ == "__main__":
    # Quick sanity check: print a few words and their strongest context words.
    docs = load_documents()
    vectors = build_word_vectors(docs)
    print(f"Built vectors for {len(vectors)} words.\n")
    for word in ("dog", "oven", "telescope", "workout"):
        if word in vectors:
            top = sorted(vectors[word].items(), key=lambda kv: -kv[1])[:6]
            neighbors = ", ".join(w for w, _ in top)
            print(f"  {word:<10} lives near: {neighbors}")
