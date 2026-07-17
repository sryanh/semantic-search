# Semantic Search — from scratch, stdlib only ✨

A tiny semantic search engine built with **zero external dependencies** —
just the Python standard library. Instead of matching keywords, it matches
*meaning*: a search for "puppy training" should surface dog documents even
when they don't contain the word "puppy".

## How it works (the 60-second version)

Real semantic search uses neural embedding models. Without external
libraries we can't run one of those — so we build our own word vectors
using the idea those models are based on, the **distributional hypothesis**:

> Words that appear in similar contexts have similar meanings.

The pipeline:

1. **Tokenize** every document (lowercase, split, drop stopwords).
2. **Count co-occurrences** — for each word, tally which words appear
   within 3 positions of it. A word is now described by its neighbors.
3. **PPMI weighting** — re-weight the counts so "appears together more
   than chance" scores high and "appears with everything" scores low.
   Each word is now a sparse vector: `{"dog": {"leash": 2.1, "park": 1.4, ...}}`
4. **Embed** a document or query by averaging the vectors of its words.
5. **Rank** documents by **cosine similarity** to the query vector.

Steps 1–3 are provided in `vectors.py` (read it — it's heavily commented).
Steps 4–5 are **yours to write** in `search.py`.

## Your TODOs 💖

Two functions in `search.py`, both marked with `TODO(savannah)`:

| Function | What it does | The concept you're learning |
|---|---|---|
| `cosine_similarity(a, b)` | Angle between two sparse vectors | The universal similarity measure for embeddings |
| `embed_text(text, word_vectors)` | Average word vectors into one text vector | How texts become points in "meaning space" |

Check your work as you go:

```sh
python3 -m unittest test_search.py -v
```

All tests fail with `NotImplementedError` until you start — green tests
mean you're done!

## Try it out

```sh
# Sanity-check the word vectors (works right away, no TODOs needed):
python3 vectors.py

# Once your TODOs pass the tests:
python3 search.py "training a new puppy"
python3 search.py "what should I bake for dessert"
python3 search.py --top 3 "exploring other planets"
```

Fun experiment once it works: search for a word that never appears in the
corpus verbatim and see what comes back. Then try the same query with
`grep -i` on `documents.json` and compare — that gap is the whole point
of semantic search. 🌸

## Honest limitations (a.k.a. more things you'll learn)

- **Corpus size matters.** With 40 tiny documents the vectors are noisy;
  synonyms only cluster if they actually share contexts *in this corpus*.
  Add your own notes to `documents.json` and watch quality change.
- **Word order is lost.** "dog bites man" and "man bites dog" embed
  identically. Neural models fix this; averaging can't.
- **Every search rebuilds everything.** Fine at this size — and fixing it
  is Phase 2.

## Phase 2 ideas 🎀

1. **Cache embeddings**: pickle or JSON-dump the document vectors to disk
   so repeat searches skip the rebuild.
2. **Keyword baseline**: write a plain word-overlap scorer and print both
   rankings side by side — build intuition for where semantic wins/loses.
3. **Bigger corpus**: point it at a folder of your real notes or
   downloaded text and see how the vectors improve.
4. **Graduate to real embeddings**: swap `build_word_vectors` for
   `sentence-transformers` (one pip install) and keep *your* cosine and
   search code unchanged — a nice lesson in clean interfaces.
