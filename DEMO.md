# Demo Day Runbook 🎤

## Before the presentation (5 min, do this once)

```sh
cd ~/src/projects/semantic-search
python3 -m unittest test_search.py     # expect: OK — if not, DO NOT PANIC, git checkout .
python3 search.py "training a new puppy"   # warm-up: confirm results look right
```

- Bump terminal font size (⌘+ in Terminal/iTerm) until readable from the back row.
- Clear the screen before starting: `clear`

## Demo 1 — The hook: keyword search fails, semantic search doesn't

```sh
grep -i "exploring" documents.json ts_document.json mtg_document.json
```
(Silence. Nothing. Let it hang for a beat.)

```sh
python3 search.py --top 3 "exploring other planets"
```
(Exoplanets, Mars, Saturn — the word "exploring" appears nowhere in the corpus.)

## Demo 2 — Show what the machine learned, from counting alone

```sh
python3 vectors.py
```
Point at `dog lives near: adopted, rescue, friendly...` — nobody labeled
anything; this fell out of counting neighbors + PPMI.

## Demo 3 — Interactive mode (the crowd-pleaser)

```sh
python3 search.py
```
Queries that land well:

- `training a new puppy`
- `getting revenge on someone who wronged you`   ← Taylor corpus shines
- `peter pan and the lost boys`
- `bending the elements in battle`               ← MTG corpus
- `friendly neighborhood hero swinging through the city`
- then: **take queries from the audience** (this is the best part)

Exit with `q`, empty line, or Ctrl+C (it exits cleanly, no traceback).

## Demo 4 — The honest failures (do these on purpose, near the end)

- `songs about revenge` → ranks oddly. Lesson: "song" appears in 200+ docs
  and swamps the query. Describe the meaning, skip the meta-words.
- `gym` → no matches. Lesson: vectors only know what the corpus taught them.

## If something breaks mid-demo

- Weird results ≠ broken. Say "great, let's talk about why" — every miss
  is a teaching moment about corpus statistics.
- Actually broken (traceback): `git stash && python3 search.py` gets you
  back to the last committed working state in one line.
- Audience query with an apostrophe or quotes crashes the shell in
  one-shot mode? Use interactive mode — `input()` doesn't care about
  shell quoting.

## Numbers on your slides (re-verify morning-of)

```sh
python3 vectors.py        # vocabulary count + neighbor examples
```
If the corpus changed since the slides were made, update the slide numbers.
