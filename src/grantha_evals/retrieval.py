"""Retrieval few-shot: BM25 over a Sanskrit-English pair set, after dropping every pair that overlaps an evaluated item.

The retrieve-similar-pairs recipe is the RAG arm of the Mitrasamgraha paper (arXiv 2601.07314), with BM25 over
character 4-grams in place of its LaBSE retriever."""
import re
import unicodedata

import bm25s
from indic_transliteration import sanscript

SHOTS = 5
# a pair overlaps an item when this share of the shorter side's n-grams is in the other
OVERLAP = 0.3
SANSKRIT_N = 8
ENGLISH_N = 25
# shorter pairs are no use as examples and too short to screen
MIN_LETTERS = 20
# a contiguous run of this many Sanskrit letters is a quotation, however small a share of either unit it is
RUN = 24
# other romanisations of the same letters (ISO 15919), then anusvara and the nasal of a following stop's class, all
# written m: whether a final m shows as anusvara depends on the next word, which a quotation may not share
SPELLINGS = (("r\u0325\u0304", "ṝ"), ("r\u0325", "ṛ"), ("l\u0325", "ḷ"), ("m\u0310", ""), ("ṁ", "m"), ("ṃ", "m"), ("ē", "e"), ("ō", "o"), ("ḻ", "ḷ"))
NASAL = re.compile(r"ṅ(?=[kg])|ñ(?=[cj])|ṇ(?=[ṭḍ])|n(?=[td])")
VERSE_BREAK = re.compile(r"[।॥|/\n]+")
# formulas that unrelated texts share: a closing colophon and an opening "X uvāca"
COLOPHON = re.compile(r"itiśrī.*")
SPEAKER = re.compile(r"^.{0,30}?uvāca")


def squash(text):
    """Letters only, romanised, in one spelling: spacing, punctuation, numbering and script cannot hide an overlap."""
    if any("\u0900" <= c <= "\u097f" for c in text):
        text = sanscript.transliterate(text, sanscript.DEVANAGARI, sanscript.IAST)
    s = "".join(c for c in unicodedata.normalize("NFC", text).lower() if unicodedata.category(c)[0] in "LM")
    for other, ours in SPELLINGS:
        s = s.replace(other, ours)
    return NASAL.sub("m", s)


def _body(text):
    return SPEAKER.sub("", COLOPHON.sub("", squash(text)))


def _windows(s, n):
    return (s[k : k + n] for k in range(len(s) - n + 1))


def _quotes(refs):
    """A test for whether a text shares a half verse (a part between dandas) or a run of RUN letters with any of `refs`."""
    lengths = range(MIN_LETTERS, RUN + 1)
    windows = {n: set() for n in lengths}
    halves = {n: set() for n in lengths}
    for ref in refs:
        body = _body(ref)
        for n in lengths:
            windows[n].update(_windows(body, n))
        for half in map(_body, VERSE_BREAK.split(ref)):
            # longer halves are caught as runs
            if MIN_LETTERS <= len(half) < RUN:
                halves[len(half)].add(half)

    def test(text):
        body = _body(text)
        if any(w in windows[RUN] for w in _windows(body, RUN)):
            return True
        if any(halves[n] and not halves[n].isdisjoint(_windows(body, n)) for n in range(MIN_LETTERS, RUN)):
            return True
        return any(MIN_LETTERS <= len(h) < RUN and h in windows[len(h)] for h in map(_body, VERSE_BREAK.split(text)))

    return test


def _grams(s, n):
    return {s[k : k + n] for k in range(max(len(s) - n + 1, 1))}


def _overlaps(refs, n):
    """A test for whether a text shares OVERLAP of its n-grams, or of a reference's, with any one of `refs`."""
    sizes, index = [], {}
    for k, ref in enumerate(refs):
        grams = _grams(squash(ref), n)
        sizes.append(len(grams))
        for g in grams:
            index.setdefault(g, []).append(k)

    def test(text):
        grams = _grams(squash(text), n)
        shared = {}
        for g in grams:
            for k in index.get(g, ()):
                shared[k] = shared.get(k, 0) + 1
        return any(c >= OVERLAP * min(len(grams), sizes[k]) for k, c in shared.items())

    return test


def screen(pairs, items):
    """The pairs that overlap no item on either the Sanskrit or the English side, nor quote one."""
    refs = [i["sanskrit"] for i in items]
    sanskrit, quotes = _overlaps(refs, SANSKRIT_N), _quotes(refs)
    english = _overlaps([i["english"] for i in items], ENGLISH_N)
    return [
        p for p in pairs
        if len(squash(p["sanskrit"])) >= MIN_LETTERS
        and not sanskrit(p["sanskrit"])
        and not quotes(p["sanskrit"])
        and not english(p["english"])
    ]


def _tokens(text):
    s = squash(text)
    return [s[k : k + 4] for k in range(max(len(s) - 3, 1))]


def retriever(pairs):
    """`shots(sanskrit, k)`: the k most similar pairs, the closest last so that it sits next to the question."""
    index = bm25s.BM25()
    index.index([_tokens(p["sanskrit"]) for p in pairs], show_progress=False)

    def shots(sanskrit, k):
        found, _ = index.retrieve([_tokens(sanskrit)], k=k, show_progress=False)
        return [pairs[i] for i in found[0][::-1]]

    return shots
