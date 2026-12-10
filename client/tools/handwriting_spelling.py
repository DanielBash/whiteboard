"""Осторожная словарная коррекция текста, полученного из рукописного ввода."""

import re
from functools import lru_cache

from spellchecker import SpellChecker

from .handwriting_notation import looks_formula

_TOKEN = re.compile(r"[A-Za-zА-Яа-яЁё]+(?:[.'’_/@-][A-Za-zА-Яа-яЁё0-9]+)*")
_EN = re.compile(r"[a-z]+")
_RU = re.compile(r"[а-яё]+")



@lru_cache(maxsize=2)
def _dictionary(language):
    return SpellChecker(language=language)


@lru_cache(maxsize=4096)
def _correct_word(word, language):
    dictionary = _dictionary(language)
    counts = dictionary.word_frequency.dictionary
    if word in counts:
        return word
    neighbors = dictionary.known(dictionary.edit_distance_1(word))
    required_count = 80
    ratio = 2
    if not neighbors and 5 <= len(word) <= 14:
        neighbors = dictionary.candidates(word) or ()
        required_count = 500
        ratio = 4
    ranked = sorted(neighbors, key=lambda value: (-counts.get(value, 0), value))
    if not ranked:
        return word
    first = ranked[0]
    second_count = counts[ranked[1]] if len(ranked) > 1 else 0
    if counts[first] < max(required_count, second_count * ratio):
        return word
    return first


def _substitute(text, correct_word):
    if looks_formula(text):
        return text

    def correct_token(match):
        word = match[0]
        if not 3 <= len(word) <= 20 or not word.islower():
            return word
        if _EN.fullmatch(word):
            return correct_word(word, "en")
        if _RU.fullmatch(word):
            return correct_word(word, "ru")
        return word

    return _TOKEN.sub(correct_token, text)


def correct_text(text):
    return _substitute(text, _correct_word)
