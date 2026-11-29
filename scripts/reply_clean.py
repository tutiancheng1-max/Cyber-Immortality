"""Clean up model-generated replies (the notebooks carry the same code; this copy is for local testing and for handling downloaded candidates).

cut_reply(text)      Cut at the first junk token, or where the model starts speaking for the other person
is_loop(text)        Whether it has fallen into repetition
(@@PERSON@@ is filled in from config.py when the notebooks are generated)
usable(raw)          Whether an old candidate is still worth keeping: the model meant to stop (hit junk, or ended naturally) and it isn't a loop
"""
import re

STICKER = re.compile(r'\[[^\[\]\n]{1,12}\]')
JUNK = re.compile(
    r'[A-Za-z]*[a-z][A-Z][a-z]+[A-Z][A-Za-z]*'                     # multiple camel humps: CppCodeGenWriteBarrier
    r'|[A-Za-z]*[a-z]{3,}[A-Z][a-z]{3,}[A-Za-z]*'                  # adaptiveStyles, JSBracketAccess (iMessage doesn't count)
    r'|[฀-๿Ѐ-ӿༀ-࿿ᴀ-ᶿꀀ-꓏]'   # Thai, Cyrillic, Tibetan, phonetic, Yi
    r'|[぀-ヿ∀-⋿]'                               # Japanese kana, math symbols
    r'|[\U00010000-\U0001EFFF\U0001FB00-\U0003FFFF]'               # rare Unicode planes (not emoji)
    r'|/[a-z]{5,}'                                                 # /ayushman
    r'|(?:^|\n)\s*(?:user|User|用户|assistant|朋友|@@PERSON@@)\s*[:：]?\s*(?:\n|$)')   # starts speaking for the other person
LOOP = re.compile(r'(.{1,12}?)\1{3,}', re.S)
NATURAL_MAX = 80   # with max_new_tokens=96, uncut text longer than this almost always ran into the limit (never stopped)


def cut_reply(text):
    masked = STICKER.sub(lambda m: '\0' * len(m.group(0)), text)   # stickers like [NoProb] aren't junk
    m = JUNK.search(masked)
    return (text[:m.start()] if m else text).strip()


def is_loop(text):
    t = STICKER.sub('§', text)                     # one sticker counts as 1 character
    for m in LOOP.finditer(t):
        if len(m.group(0)) >= (40 if set(m.group(1)) <= set('哈§') else 20):   # people spam 哈哈哈 and stickers, so be lenient
            return True
    lines = [l.strip() for l in text.split('\n') if l.strip()]
    return len(lines) >= 4 and len(set(lines)) <= len(lines) / 2      # more than half the lines are repeats


def usable(raw):
    """Return the cleaned text for an old candidate, or None if it can't be used."""
    t = cut_reply(raw)
    stopped = t != raw.strip() or len(raw) <= NATURAL_MAX          # hit junk = it meant to stop there
    if not t or not stopped or is_loop(t):
        return None
    return t
