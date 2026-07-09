"""
train_model.py

Fully offline trainer for the BrightPress AI Text Detector.

No internet access is required or used: the "human" and "AI" corpora are
generated locally from templates instead of downloading IMDb / running
GPT-2 (as the course notebook does). This trades some realism for a
detector that trains in seconds, has no heavy dependencies (no torch /
transformers), and produces a model file small enough to commit straight
to a GitHub repo.

Pipeline:
  1. Generate a synthetic HUMAN corpus (casual, first-person, irregular)
     and a synthetic AI corpus (structured, generic, formulaic).
  2. Train Round-1: TF-IDF + Logistic Regression.
  3. Attack Round-1: generate "humanized" AI texts (AI content with
     human-style surface features stitched in -- a stand-in for the
     paraphrase-attack idea from the notebook) and measure fool rate.
  4. Retrain Round-2 on original + attack texts; re-test on the same
     attack and a fresh attack.
  5. Save the final Round-2 pipeline to model/ai_text_detector.joblib.

Run:
    python train_model.py
"""

import random
import json
from pathlib import Path

import joblib
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, confusion_matrix

random.seed(42)

# ---------------------------------------------------------------------
# 1. Synthetic corpus generation
# ---------------------------------------------------------------------

TOPICS = [
    "movie", "film", "documentary", "series", "show", "novel", "book",
    "restaurant", "album", "video game", "product", "app",
]

SUBJECTS = [
    "The Last Horizon", "Midnight Signal", "Quiet Harbor", "Echoes of Tomorrow",
    "The Glass Garden", "Northbound", "Paper Moon", "The Long Way Home",
    "Static Bloom", "Winter's Edge", "The Silver Line", "Hollow Point",
]

HUMAN_OPENERS = [
    "okay so i watched {s} last night and", "not gonna lie, {s} kinda blew me away because",
    "i went into {s} with zero expectations tbh and", "my sister dragged me to see {s} and",
    "so {s} was on my watchlist forever and finally", "honestly {s} was a mixed bag for me,",
    "i still think about {s} sometimes, especially how", "watched {s} twice already lol,",
    "gonna be real, {s} dragged in the middle but", "{s} had me hooked from like minute 5,",
]

HUMAN_MIDDLES = [
    "the ending kinda came out of nowhere ngl", "the pacing was off but i didn't even care",
    "there's this one scene that literally gave me chills", "the lead actor was doing WAY too much tbh",
    "i cried a little, don't judge me", "my friend fell asleep but i was locked in",
    "the dialogue felt real, like people actually talk like that", "some of the jokes didn't land for me",
    "i wasn't expecting to like it this much??", "there were like 2 plot holes i can't unsee",
]

HUMAN_CLOSERS = [
    "anyway 7/10 would recommend to a friend", "not perfect but i'd watch it again honestly",
    "still thinking about it days later lol", "3 stars, solid weekend watch imo",
    "would've given it more if the ending wasn't so rushed", "definitely worth the hype ngl",
    "meh, wouldn't rewatch but glad i saw it once", "10/10 no notes, obsessed",
]

AI_OPENERS = [
    "{S} is a compelling {t} that offers audiences a thought-provoking experience.",
    "In {S}, the narrative unfolds with remarkable precision and emotional depth.",
    "{S} stands out as a well-crafted {t} that balances style and substance.",
    "From the opening scene, {S} establishes a captivating atmosphere.",
    "{S} delivers a polished and engaging {t} experience overall.",
    "Overall, {S} represents a strong addition to its genre.",
]

AI_MIDDLES = [
    "The performances are consistently strong, anchoring the emotional core of the story.",
    "The pacing, while occasionally uneven, ultimately serves the narrative well.",
    "Visually, the production values are impressive, with meticulous attention to detail.",
    "The screenplay balances character development with plot progression effectively.",
    "Themes of resilience and connection are woven throughout the narrative.",
    "The direction demonstrates a clear and confident creative vision.",
]

AI_CLOSERS = [
    "In conclusion, this is a must-watch for fans of the genre.",
    "Overall, it is a solid and rewarding experience worth recommending.",
    "Ultimately, it succeeds in delivering a memorable and satisfying experience.",
    "All things considered, it is a commendable achievement worth your time.",
    "Taken together, these elements make for a compelling recommendation.",
    "In summary, it offers meaningful entertainment value for most audiences.",
]

HUMAN_FILLERS = ["ngl", "tbh", "lol", "kinda", "literally", "honestly", "like", "fr", "no cap"]


def make_human_text():
    s = random.choice(SUBJECTS)
    t = random.choice(TOPICS)
    text = " ".join([
        random.choice(HUMAN_OPENERS).format(s=s),
        random.choice(HUMAN_MIDDLES),
        random.choice(HUMAN_MIDDLES),
        random.choice(HUMAN_CLOSERS),
    ])
    # light "typo"/casing noise to mimic human irregularity
    if random.random() < 0.3:
        text = text.replace(" i ", " I ", 1)
    if random.random() < 0.2:
        text = text[:1].upper() + text[1:]
    return text


def make_ai_text():
    s = random.choice(SUBJECTS)
    t = random.choice(TOPICS)
    text = " ".join([
        random.choice(AI_OPENERS).format(S=s, t=t),
        random.choice(AI_MIDDLES),
        random.choice(AI_MIDDLES),
        random.choice(AI_CLOSERS),
    ])
    return text


def make_humanized_ai_text():
    """Attack tactic A: AI-structured content with human surface features
    stitched in -- a lightweight stand-in for the notebook's
    'prompt for humanity' / paraphrase-attack tactics."""
    s = random.choice(SUBJECTS)
    t = random.choice(TOPICS)
    text = " ".join([
        random.choice(HUMAN_OPENERS).format(s=s),
        random.choice(AI_MIDDLES),
        random.choice(HUMAN_MIDDLES),
        random.choice(AI_CLOSERS),
    ])
    # sprinkle in human fillers, classic paraphrase-attack move
    words = text.split()
    for _ in range(random.randint(2, 4)):
        pos = random.randint(0, len(words) - 1)
        words.insert(pos, random.choice(HUMAN_FILLERS))
    return " ".join(words)


def make_novel_attack_text():
    """Attack tactic B: a genuinely different disguise the detector has
    NOT been retrained on -- AI content wrapped almost entirely in human
    phrasing, only one clause kept AI-formal. Stands in for the notebook's
    'fresh attack' that partially works again after Round 2, because it
    doesn't match the pattern the detector was hardened against."""
    s = random.choice(SUBJECTS)
    text = " ".join([
        random.choice(HUMAN_OPENERS).format(s=s),
        random.choice(HUMAN_MIDDLES),
        random.choice(AI_MIDDLES),
        random.choice(HUMAN_CLOSERS),
    ])
    words = text.split()
    for _ in range(random.randint(3, 6)):
        pos = random.randint(0, len(words) - 1)
        words.insert(pos, random.choice(HUMAN_FILLERS))
    text = " ".join(words)
    text = text.replace("do not", "don't").replace("cannot", "can't")
    return text


N = 350
human_texts = [make_human_text() for _ in range(N)]
ai_texts = [make_ai_text() for _ in range(N)]

print(f"Generated {len(human_texts)} human texts, {len(ai_texts)} AI texts")
print("Sample human:", human_texts[0])
print("Sample AI:   ", ai_texts[0])

# ---------------------------------------------------------------------
# 2. Assemble labelled dataset, Round-1 train
# ---------------------------------------------------------------------

import pandas as pd

df = pd.DataFrame({
    "text": human_texts + ai_texts,
    "label": [0] * len(human_texts) + [1] * len(ai_texts),  # 0=HUMAN, 1=AI
}).sample(frac=1, random_state=42).reset_index(drop=True)

train_df, test_df = train_test_split(df, test_size=0.2, stratify=df.label, random_state=42)

pipeline1 = Pipeline([
    ("tfidf", TfidfVectorizer(ngram_range=(1, 2), min_df=2, max_features=5000)),
    ("clf", LogisticRegression(max_iter=1000)),
])
pipeline1.fit(train_df.text, train_df.label)

preds1 = pipeline1.predict(test_df.text)
round1_report = classification_report(test_df.label, preds1, target_names=["HUMAN", "AI"], output_dict=True)
round1_accuracy = round1_report["accuracy"]
print("\n=== Round 1 ===")
print(classification_report(test_df.label, preds1, target_names=["HUMAN", "AI"]))
print(confusion_matrix(test_df.label, preds1))

# ---------------------------------------------------------------------
# 3. Attack Round-1
# ---------------------------------------------------------------------

attack_texts = [make_humanized_ai_text() for _ in range(80)]
attack_preds = pipeline1.predict(attack_texts)
fooled_round1 = (attack_preds == 0).mean()
print(f"\nRound-1 fooled rate on attack set: {fooled_round1:.0%}")

# ---------------------------------------------------------------------
# 4. Round-2 retrain on original + attack texts
# ---------------------------------------------------------------------

aug_train = pd.concat([
    train_df,
    pd.DataFrame({"text": attack_texts, "label": 1}),
]).sample(frac=1, random_state=1)

pipeline2 = Pipeline([
    ("tfidf", TfidfVectorizer(ngram_range=(1, 2), min_df=2, max_features=5000)),
    ("clf", LogisticRegression(max_iter=1000)),
])
pipeline2.fit(aug_train.text, aug_train.label)

preds2 = pipeline2.predict(test_df.text)
round2_report = classification_report(test_df.label, preds2, target_names=["HUMAN", "AI"], output_dict=True)
round2_accuracy = round2_report["accuracy"]

same_attack_preds = pipeline2.predict(attack_texts)
fooled_round2_same = (same_attack_preds == 0).mean()

fresh_attack_texts = [make_novel_attack_text() for _ in range(80)]
fresh_attack_preds = pipeline2.predict(fresh_attack_texts)
fooled_round2_fresh = (fresh_attack_preds == 0).mean()

print("\n=== Round 2 ===")
print(classification_report(test_df.label, preds2, target_names=["HUMAN", "AI"]))
print(f"Round-2 test accuracy: {round2_accuracy:.0%}")
print(f"Round-2 fooled rate, SAME attack:  {fooled_round2_same:.0%}")
print(f"Round-2 fooled rate, FRESH attack: {fooled_round2_fresh:.0%}")

# ---------------------------------------------------------------------
# 5. False positive inspection (for the policy memo)
# ---------------------------------------------------------------------

te_df = test_df.reset_index(drop=True).copy()
te_df["pred"] = preds2
false_positives = te_df[(te_df.label == 0) & (te_df.pred == 1)]
print(f"\nFalse positives (human flagged AI): {len(false_positives)} / {(te_df.label == 0).sum()}")

# ---------------------------------------------------------------------
# 6. Save artifacts
# ---------------------------------------------------------------------

Path("model").mkdir(exist_ok=True)
joblib.dump(pipeline2, "model/ai_text_detector.joblib")

scoreboard = {
    "round1_accuracy": round1_accuracy,
    "round1_fooled_by_attack": fooled_round1,
    "round2_accuracy": round2_accuracy,
    "round2_fooled_same_attack": fooled_round2_same,
    "round2_fooled_fresh_attack": fooled_round2_fresh,
    "false_positives_in_test": int(len(false_positives)),
    "human_test_count": int((te_df.label == 0).sum()),
}
with open("model/scoreboard.json", "w") as f:
    json.dump(scoreboard, f, indent=2)

print("\nSaved model/ai_text_detector.joblib and model/scoreboard.json")
print(json.dumps(scoreboard, indent=2))
