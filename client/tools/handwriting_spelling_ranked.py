"""Experimental spelling correction with a weighted repeated-letter error.

Uses the same dictionaries and conservative case/formula rules as the baseline.
No handwriting examples are used by the ranker.
"""
import math
from functools import lru_cache

from . import handwriting_spelling as base


def _error_cost(word, candidate):
    # Accidentally repeating (or omitting one of) two adjacent identical
    # letters is more plausible than replacing an unrelated character.
    for i in range(len(word) - 1):
        if word[i] == word[i + 1] and word[:i] + word[i + 1:] == candidate:
            return 0.3
    for i in range(len(candidate) - 1):
        if candidate[i] == candidate[i + 1] and candidate[:i] + candidate[i + 1:] == word:
            return 0.3
    return 1.0


@lru_cache(maxsize=4096)
def _correct_word(word, language):
    dictionary = base._dictionary(language)
    counts = dictionary.word_frequency.dictionary
    if word in counts:
        return word
    neighbors = dictionary.known(dictionary.edit_distance_1(word))
    if not neighbors:
        return base._correct_word(word, language)
    ranked = sorted(
        ((math.log(counts[value]) - 2 * _error_cost(word, value), value)
         for value in neighbors if counts[value] >= 80), reverse=True,
    )
    if not ranked or len(ranked) > 1 and ranked[0][0] - ranked[1][0] < math.log(2):
        return word
    return ranked[0][1]


def correct_text(text):
    return base._substitute(text, _correct_word)
