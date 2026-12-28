"""Conservative English drafts. Unsupported sequences remain available for editing."""

SUBJECT = {"me": "I", "i": "I", "you": "you", "he": "he", "she": "she", "we": "we", "they": "they"}
TIMES = {"today": "today", "yesterday": "yesterday", "tomorrow": "tomorrow"}
VERBS = {
    "drink": ("drinks", "drank"),
    "eat": ("eats", "ate"),
    "go": ("goes", "went"),
    "write": ("writes", "wrote"),
    "cook": ("cooks", "cooked"),
    "come": ("comes", "came"),
}
OBJECTS = {
    "drink": {"tea", "water"},
    "eat": {"food", "vegetables"},
    "go": {"home", "school", "market"},
    "cook": {"food", "vegetables"},
    "write": set(),
    "come": {"home"},
}
PHRASES = {
    ("hello", "thank_you"): "Hello, thank you.",
    ("please", "help", "me"): "Please help me.",
    ("help", "me", "please"): "Please help me.",
    ("how_are_you",): "How are you?",
    ("what_is_your_name",): "What is your name?",
    ("thank_you",): "Thank you.",
}


def draft(tokens):
    words = tuple(t.lower() for t in tokens)
    if words in PHRASES:
        return PHRASES[words]
    if not words or any(t in {"unknown", "unknown_sign", "uncertain", "idle"} for t in words):
        return ""
    if len(words) == 1:
        return words[0].replace("_", " ").capitalize()
    if len(words) == 2 and words[0] in SUBJECT and words[1] == "where":
        pronoun = SUBJECT[words[0]]
        return f"Where {'am' if pronoun == 'I' else 'is' if pronoun in ('he', 'she') else 'are'} {pronoun}?"
    if words[0] == "please" and words[1] in VERBS and len(words) == 2:
        return f"Please {words[1]}."
    when = TIMES.get(words[0])
    if when:
        words = words[1:]
    if not words or words[0] not in SUBJECT:
        return ""
    who = SUBJECT[words[0]]
    third = who in ("he", "she")
    body = words[1:]
    negative = body[-1:] in [("not",), ("no",)]
    if negative:
        body = body[:-1]
    verbs = [t for t in body if t in VERBS]
    if len(set(verbs)) != 1 or len(verbs) > 2:
        return ""
    verb = verbs[0]
    obj = [t for t in body if t != verb]
    if len(obj) > 1 or (obj and obj[0] not in OBJECTS[verb]):
        return ""
    if obj == ["market"]:
        obj = ["to the market"]
    elif obj == ["school"]:
        obj = ["to school"]
    if when == "tomorrow":
        action = "will " + ("not " if negative else "") + verb
    elif negative:
        action = ("did" if when == "yesterday" else "does" if third else "do") + " not " + verb
    else:
        action = VERBS[verb][1] if when == "yesterday" else VERBS[verb][0] if third else verb
    parts = [who, action, *obj]
    if len(verbs) == 2:
        parts.append("again")
    if when:
        parts.append(when)
    return " ".join(parts).capitalize() + "."


def translate_reviewed(glosses, lexicon):
    """Preserve the recorded sentence. Never fill in a name, number or ambiguous intent."""
    key = " ".join(glosses.upper().split())
    if key in {
        "WHAT YOU DO",
        "HE SHE MY FRIEND",
        "WHICH COLLEGE SCHOOL YOU FROM",
        "I LIKE YOU I LOVE YOU",
        "NO NEED WORRY DONT WORRY",
        "TURN ON LIGHT TURN OFF LIGHT",
        "MY NAME XXXXXXXX",
        "I (AGE)",
    }:
        return ""
    raw = lexicon.get(key, "").strip().lower()
    if not raw:
        return ""
    cleanup = {
        "i dont agree": "I don't agree.",
        "i am in dilemma what to do": "I am in a dilemma about what to do.",
        "i am suffering from fever": "I am suffering from a fever.",
        "what you want": "What do you want?",
        "tell me truth": "Tell me the truth.",
        "had your food": "Have you had your food?",
        "i am fine. thank you sir": "I am fine. Thank you, sir.",
        "hi how are you": "Hi, how are you?",
        "i was stopped by some one": "I was stopped by someone.",
        "you do anything, i do not care": "You can do anything. I do not care.",
        "you need a medicine, take this one": "You need medicine. Take this one.",
    }
    if raw in cleanup:
        return cleanup[raw]
    question = raw.split()[0] in {
        "what",
        "why",
        "how",
        "who",
        "can",
        "are",
        "where",
        "when",
        "which",
        "shall",
        "could",
    } or raw.startswith("do you ")
    text = " ".join("I" if w == "i" else w for w in raw.split())
    return text[0].upper() + text[1:].rstrip(".?") + ("?" if question else ".")
