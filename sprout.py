"""
SPROUT  -  learn how AI learns from data, step by step, with pictures.

What this one file does:
  1. Makes a deliberately MESSY dataset of product reviews (like real life!)
  2. Shows you what is wrong with it
  3. CLEANS it
  4. LABELS the reviews that have no label
  5. TRAINS a small AI (machine learning model)
  6. TESTS the AI on reviews it has never seen
  7. Lets you type your own review and see what the AI thinks

Run it:   python sprout.py
Options:  --no-show         save pictures only (do not open windows)
          --no-interactive  skip the "type your own review" part
"""

import argparse
import random
import re
import sys
import textwrap
from pathlib import Path

import matplotlib

if "--no-show" in sys.argv:          # must be set before pyplot is imported
    matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix
from sklearn.model_selection import train_test_split

OUT = Path("sprout_output")
GREEN, RED, BLUE, GREY, ORANGE = "#2e9e5b", "#d64545", "#3b7dd8", "#9aa0a6", "#f0932b"

# --------------------------------------------------------------------------
# Small helpers for friendly printing and showing pictures
# --------------------------------------------------------------------------
ARGS = None


def banner(number, title):
    print("\n" + "=" * 70)
    print(f"  STEP {number}: {title}")
    print("=" * 70)


def say(text):
    print(textwrap.fill(text, width=70))


def show(fig, filename):
    """Save the picture to disk, and open it in a window (unless --no-show)."""
    OUT.mkdir(exist_ok=True)
    path = OUT / filename
    fig.savefig(path, dpi=130, bbox_inches="tight")
    print(f"  [picture saved: {path}]")
    if ARGS.no_show:
        plt.close(fig)
    else:
        print("  >> A picture window opened. Look at it, then CLOSE it to continue.")
        plt.show()


# --------------------------------------------------------------------------
# STEP 0: Make a messy dataset (this pretends to be data from the real world)
# --------------------------------------------------------------------------
POSITIVE_PHRASES = [
    "i love this product", "absolutely fantastic quality", "works great and arrived fast",
    "highly recommend it", "excellent value for the money", "very happy with my purchase",
    "amazing and easy to use", "best purchase this year", "wonderful experience",
    "super comfortable and well made",
]
NEGATIVE_PHRASES = [
    "i hate this product", "terrible quality", "broke after two days",
    "complete waste of money", "very disappointed with it", "awful and hard to use",
    "worst purchase this year", "horrible experience", "poorly made and uncomfortable",
    "do not buy this",
]
FILLER_PHRASES = [
    "the box was blue", "delivery on tuesday", "i bought it for my brother",
    "it came in a package", "ordered last month",
]
ITEMS = ["lamp", "backpack", "kettle", "keyboard", "jacket", "blender", "speaker", "wallet",
         "chair", "headset", "mug", "watch", "pillow", "router", "toaster"]
LABEL_SPELLINGS = {
    "positive": ["positive", "Positive", "POSITIVE", "pos", "P", "1"],
    "negative": ["negative", "Negative", "NEGATIVE", "neg", "N", "0"],
}


def make_messy_dataset(path, n=500, seed=42):
    rng = random.Random(seed)
    rows = []
    for _ in range(n):
        truth = rng.choice(["positive", "negative"])
        same, other = (POSITIVE_PHRASES, NEGATIVE_PHRASES) if truth == "positive" \
            else (NEGATIVE_PHRASES, POSITIVE_PHRASES)
        parts = rng.sample(same, k=rng.choice([1, 2]))
        if rng.random() < 0.10:                       # a confusing, mixed review
            parts.append(rng.choice(other))
        parts.insert(rng.randrange(len(parts) + 1), f"my {rng.choice(ITEMS)} review")
        if rng.random() < 0.5:                        # some meaningless filler
            parts.insert(rng.randrange(len(parts) + 1), rng.choice(FILLER_PHRASES))
        text = ". ".join(parts)
        text = text.capitalize()

        # --- add real-world mess to the text ---
        if rng.random() < 0.10:
            text = text.upper()
        if rng.random() < 0.15:
            text = "   " + text.replace(" ", "   ", 1) + "  "
        if rng.random() < 0.08:
            text = f"<p>{text}</p>"
        if rng.random() < 0.06:
            text += " http://spam-site.example/win"
        if rng.random() < 0.15:
            text += "!!!"

        # --- add real-world mess to the label ---
        given = truth
        if rng.random() < 0.04:                       # a human made a mistake
            given = "negative" if truth == "positive" else "positive"
        label = rng.choice(LABEL_SPELLINGS[given])
        r = rng.random()
        if r < 0.15:
            label = ""                                # nobody labeled it
        elif r < 0.17:
            label = rng.choice(["???", "n/a"])        # junk label
        if rng.random() < 0.04:
            text = rng.choice(["", "   "])            # empty review
        rows.append({"text": text, "label": label, "secret_truth": truth})

    for _ in range(20):                               # exact duplicates
        rows.append(dict(rng.choice(rows)))
    for _ in range(10):                               # near duplicates
        copy = dict(rng.choice(rows))
        copy["text"] = "  " + copy["text"].upper()
        rows.append(copy)

    rng.shuffle(rows)
    pd.DataFrame(rows).to_csv(path, index=False)


# --------------------------------------------------------------------------
# The cleaning and labeling tools
# --------------------------------------------------------------------------
LABEL_FIX = {
    "positive": "positive", "pos": "positive", "p": "positive", "1": "positive",
    "negative": "negative", "neg": "negative", "n": "negative", "0": "negative",
}


def is_blank(value):
    return value is None or (isinstance(value, float) and np.isnan(value)) or str(value).strip() == ""


def clean_text(text):
    text = re.sub(r"<[^>]+>", " ", text)              # remove HTML tags
    text = re.sub(r"https?://\S+", " ", text)         # remove web links
    text = text.lower()                               # CAPS -> lowercase
    text = re.sub(r"[^a-z0-9\s']", " ", text)         # remove punctuation
    text = re.sub(r"\s+", " ", text).strip()          # fix extra spaces
    return text


def fix_label(label):
    if is_blank(label):
        return np.nan
    return LABEL_FIX.get(str(label).strip().lower(), np.nan)


GOOD_WORDS = {"love", "fantastic", "great", "recommend", "excellent", "happy", "amazing",
              "easy", "best", "wonderful", "comfortable", "well", "fast", "value"}
BAD_WORDS = {"hate", "terrible", "broke", "waste", "disappointed", "awful", "hard",
             "worst", "horrible", "poorly", "uncomfortable", "not", "complete"}


def auto_label(text):
    """A tiny rule-based labeler: count good words vs bad words."""
    words = set(text.split())
    score = len(words & GOOD_WORDS) - len(words & BAD_WORDS)
    if score > 0:
        return "positive"
    if score < 0:
        return "negative"
    return np.nan                                     # can't decide -> leave it


# --------------------------------------------------------------------------
# Pictures
# --------------------------------------------------------------------------
def draw_text_panel(ax, title, lines):
    ax.axis("off")
    ax.set_title(title, fontweight="bold", loc="left")
    ax.text(0, 1, "\n".join(lines), va="top", ha="left", family="monospace", fontsize=8.5,
            transform=ax.transAxes)


def picture_raw_problems(problems, raw_label_counts):
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5), constrained_layout=True)
    fig.suptitle("Picture 1: What is wrong with the RAW data?", fontsize=14, fontweight="bold")
    names, values = list(problems.keys()), list(problems.values())
    axes[0].barh(names, values, color=RED)
    axes[0].invert_yaxis()
    axes[0].set_title("Problems found (number of rows)")
    for i, v in enumerate(values):
        axes[0].text(v + 1, i, str(v), va="center")
    axes[1].bar(raw_label_counts.index, raw_label_counts.values, color=ORANGE)
    axes[1].set_title("The label column: same meaning, many spellings")
    axes[1].tick_params(axis="x", rotation=45)
    show(fig, "1_raw_problems.png")


def picture_cleaning(stage_names, stage_counts, examples):
    fig, axes = plt.subplots(1, 2, figsize=(13, 5), constrained_layout=True,
                             gridspec_kw={"width_ratios": [1, 1.4]})
    fig.suptitle("Picture 2: Cleaning the data", fontsize=14, fontweight="bold")
    axes[0].barh(stage_names, stage_counts, color=BLUE)
    axes[0].invert_yaxis()
    axes[0].set_title("Rows remaining after each cleaning step")
    for i, v in enumerate(stage_counts):
        axes[0].text(v + 2, i, str(v), va="center")
    lines = []
    for before, after in examples:
        lines += textwrap.wrap("BEFORE: " + repr(before), 58)
        lines += textwrap.wrap("AFTER : " + repr(after), 58)
        lines.append("")
    draw_text_panel(axes[1], "Examples of text cleaning", lines)
    show(fig, "2_cleaning.png")


def picture_labeling(counts, rule_accuracy, rule_total):
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5), constrained_layout=True)
    fig.suptitle("Picture 3: Labeling", fontsize=14, fontweight="bold")
    names = list(counts.keys())
    axes[0].bar(names, list(counts.values()), color=[GREEN, BLUE, GREY])
    axes[0].set_title("Where did our labels come from?")
    axes[0].tick_params(axis="x", rotation=15)
    for i, v in enumerate(counts.values()):
        axes[0].text(i, v + 1, str(v), ha="center")
    axes[1].bar(["Rule labeler\n(report card)"], [rule_accuracy * 100], color=ORANGE)
    axes[1].set_ylim(0, 100)
    axes[1].set_ylabel("% correct")
    axes[1].set_title(f"Auto-labels checked against the secret answers ({rule_total} rows)")
    axes[1].text(0, rule_accuracy * 100 + 2, f"{rule_accuracy * 100:.0f}%", ha="center")
    show(fig, "3_labeling.png")


def picture_results(cm, classes, accuracy, top_good, top_bad):
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.8), constrained_layout=True)
    fig.suptitle(f"Picture 4: What the AI learned  (test accuracy: {accuracy * 100:.0f}%)",
                 fontsize=14, fontweight="bold")
    ax = axes[0]
    ax.imshow(cm, cmap="Blues")
    ax.set_xticks(range(len(classes)), labels=classes)
    ax.set_yticks(range(len(classes)), labels=classes)
    ax.set_xlabel("AI guessed")
    ax.set_ylabel("Real answer")
    ax.set_title("Test results (confusion matrix)")
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(j, i, str(cm[i, j]), ha="center", va="center", fontsize=16,
                    color="white" if cm[i, j] > cm.max() / 2 else "black")
    for ax, items, color, title in [(axes[1], top_good, GREEN, "Words that push towards POSITIVE"),
                                    (axes[2], top_bad, RED, "Words that push towards NEGATIVE")]:
        words = [w for w, _ in items]
        weights = [abs(s) for _, s in items]
        ax.barh(words, weights, color=color)
        ax.invert_yaxis()
        ax.set_title(title)
        ax.set_xlabel("strength (learned by the AI)")
    show(fig, "4_what_ai_learned.png")


def picture_more_data(sizes, scores):
    fig, ax = plt.subplots(figsize=(7, 4.5), constrained_layout=True)
    ax.plot(sizes, [s * 100 for s in scores], marker="o", color=BLUE, linewidth=2)
    ax.set_xlabel("Number of training examples the AI was given")
    ax.set_ylabel("Test accuracy (%)")
    ax.set_ylim(40, 101)
    ax.grid(alpha=0.3)
    ax.set_title("Picture 5: More (good) data = a smarter AI", fontweight="bold")
    show(fig, "5_more_data_helps.png")


# --------------------------------------------------------------------------
# The main story
# --------------------------------------------------------------------------
def main():
    global ARGS
    parser = argparse.ArgumentParser(description="Sprout: learn how AI learns from data.")
    parser.add_argument("--no-show", action="store_true", help="save pictures, do not open windows")
    parser.add_argument("--no-interactive", action="store_true", help="skip typing your own reviews")
    ARGS = parser.parse_args()

    OUT.mkdir(exist_ok=True)
    csv_path = OUT / "raw_reviews.csv"

    print("\n  SPROUT - watch an AI grow from messy data\n")
    say("Goal: build an AI that reads a product review and says whether it is "
        "POSITIVE or NEGATIVE. To do that, the AI must learn from examples: "
        "reviews that already have the right label. Real data is messy, so "
        "most of our work is preparing the data, not the AI itself.")

    # ---------------- STEP 1: look at raw data ----------------
    banner(1, "Meet the RAW data")
    make_messy_dataset(csv_path)
    raw = pd.read_csv(csv_path, dtype=str, keep_default_na=False)
    say(f"We made a messy file for you: {csv_path}  (you can open it in Excel!). "
        f"It has {len(raw)} rows. Here are 6 of them:")
    print()
    with pd.option_context("display.max_colwidth", 55, "display.width", 120):
        print(raw[["text", "label"]].head(6).to_string())
    print()
    say("The 'secret_truth' column is the real answer. Real projects do NOT have it. "
        "We only keep it to grade our work later.")

    problems = {
        "Empty review text": int(raw["text"].map(is_blank).sum()),
        "Missing label": int(raw["label"].map(is_blank).sum()),
        "Junk label (???, n/a)": int(raw["label"].isin(["???", "n/a"]).sum()),
        "Exact duplicate rows": int(raw.duplicated(subset=["text", "label"]).sum()),
        "HTML tags or web links": int(raw["text"].str.contains(r"<[^>]+>|https?://", regex=True).sum()),
        "SHOUTING IN CAPS": int(raw["text"].map(lambda t: t.strip().isupper()).sum()),
    }
    print("Problems we found:")
    for name, count in problems.items():
        print(f"   - {name}: {count}")
    picture_raw_problems(problems, raw["label"].replace("", "(blank)").value_counts())

    # ---------------- STEP 2: cleaning ----------------
    banner(2, "CLEAN the data")
    say("Rule: garbage in, garbage out. If we feed the AI messy data, it learns "
        "messy habits. So we fix what we can and remove what we cannot.")
    stage_names, stage_counts = ["Raw data"], [len(raw)]
    df = raw.copy()

    df = df[~df["text"].map(is_blank)].copy()
    stage_names.append("Remove empty reviews"); stage_counts.append(len(df))
    print(f"  a) Removed empty reviews            -> {len(df)} rows left")

    original_text = df["text"].copy()
    df["text"] = df["text"].map(clean_text)
    df = df[df["text"].str.len() > 0].copy()
    stage_names.append("Clean the text"); stage_counts.append(len(df))
    print(f"  b) Cleaned text (HTML, links, CAPS, spaces, punctuation) -> {len(df)} rows left")

    df["label"] = df["label"].map(fix_label)
    print("  c) Fixed label spellings: 'POS', 'P', '1' -> 'positive' ; 'neg', 'N', '0' -> 'negative'")
    print(f"     Junk labels became 'missing'. Labels now: {df['label'].value_counts(dropna=False).to_dict()}")

    before = len(df)
    df = df.drop_duplicates(subset="text", keep="first").copy()
    stage_names.append("Remove duplicates"); stage_counts.append(len(df))
    print(f"  d) Removed {before - len(df)} duplicates (after cleaning, copies look identical) -> {len(df)} rows left")

    examples = []
    for idx in original_text.index:
        if idx in df.index and original_text[idx].strip() != df.loc[idx, "text"]:
            examples.append((original_text[idx], df.loc[idx, "text"]))
        if len(examples) == 4:
            break
    picture_cleaning(stage_names, stage_counts, examples)

    # ---------------- STEP 3: labeling ----------------
    banner(3, "LABEL the data")
    say("The AI learns from examples with the right answer attached (a 'label'). "
        "Some rows have no label. Labeling by hand is slow, so we use a trick "
        "called weak labeling: simple rules guess the label (count good words vs. "
        "bad words). Rules are not perfect, so we only keep guesses when the rules "
        "agree on a direction, and we remember which labels came from humans.")
    df["source"] = np.where(df["label"].notna(), "human", "unlabeled")
    missing = df["label"].isna()
    guesses = df.loc[missing, "text"].map(auto_label)
    df.loc[missing, "label"] = guesses
    df.loc[missing & df["label"].notna(), "source"] = "auto (rules)"
    undecided = int(df["label"].isna().sum())
    auto_rows = df[df["source"] == "auto (rules)"]
    rule_accuracy = float((auto_rows["label"] == auto_rows["secret_truth"]).mean()) if len(auto_rows) else 0.0
    print(f"\n  Labeled by humans:        {int((df['source'] == 'human').sum())}")
    print(f"  Labeled by our rules:     {len(auto_rows)}  (correct: {rule_accuracy * 100:.0f}% - we can check because we kept the secret answers)")
    print(f"  Rules could not decide:   {undecided}  (dropped; in real life a human would label these)")
    picture_labeling(
        {"Human labels": int((df["source"] == "human").sum()),
         "Rule labels": len(auto_rows),
         "Undecided": undecided},
        rule_accuracy, len(auto_rows))
    df = df[df["label"].notna()].copy()

    # ---------------- STEP 4: numbers ----------------
    banner(4, "Turn words into NUMBERS")
    say("Computers cannot read words, only numbers. TF-IDF gives every word (and "
        "every pair of neighbouring words) a score for each review: big score = "
        "the word is important in this review but rare elsewhere. "
        "Then we split the human-labeled data into a STUDY pile (train) and an "
        "EXAM pile (test) that the AI never sees while learning. Rule-labeled "
        "rows go only into the study pile, so the exam stays honest.")
    human = df[df["source"] == "human"]
    auto = df[df["source"] == "auto (rules)"]
    train_h, test_h = train_test_split(human, test_size=0.25, random_state=42, stratify=human["label"])
    train = pd.concat([train_h, auto])
    test = test_h
    vectorizer = TfidfVectorizer(ngram_range=(1, 2), min_df=2)
    X_train = vectorizer.fit_transform(train["text"])
    X_test = vectorizer.transform(test["text"])
    y_train, y_test = train["label"].values, test["label"].values
    print(f"\n  Study pile (train): {len(train)} reviews")
    print(f"  Exam pile  (test):  {len(test)} reviews")
    print(f"  Each review became {X_train.shape[1]} numbers (one per word/word-pair).")

    # ---------------- STEP 5: training ----------------
    banner(5, "TRAIN the AI")
    say("Logistic regression looks at the study pile and adjusts one weight per "
        "word until its guesses match the labels as well as possible. That "
        "adjusting is the 'learning'.")
    model = LogisticRegression(max_iter=1000)
    model.fit(X_train, y_train)
    print("\n  Training finished!")

    # ---------------- STEP 6: testing ----------------
    banner(6, "TEST the AI on the exam pile")
    predictions = model.predict(X_test)
    accuracy = accuracy_score(y_test, predictions)
    classes = list(model.classes_)
    cm = confusion_matrix(y_test, predictions, labels=classes)
    print(f"\n  The AI got {int((predictions == y_test).sum())} of {len(y_test)} exam reviews right = {accuracy * 100:.0f}% accuracy.")
    say("Accuracy can fall below 100% because some human labels are wrong, and some reviews "
        "are mixed (both good and bad words). Real data is never perfect.")

    words = np.array(vectorizer.get_feature_names_out())
    order = np.argsort(model.coef_[0])                # classes sorted: negative, positive
    top_good = [(words[i], model.coef_[0][i]) for i in order[::-1][:8]]
    top_bad = [(words[i], model.coef_[0][i]) for i in order[:8]]
    picture_results(cm, classes, accuracy, top_good, top_bad)

    rng = np.random.default_rng(0)
    sizes, scores = [], []
    for frac in [0.05, 0.1, 0.2, 0.4, 0.7, 1.0]:
        k = max(4, int(X_train.shape[0] * frac))
        run_scores = []
        for _ in range(8):
            pick = rng.choice(X_train.shape[0], size=k, replace=False)
            if len(set(y_train[pick])) < 2:
                continue
            m = LogisticRegression(max_iter=1000).fit(X_train[pick], y_train[pick])
            run_scores.append(m.score(X_test, y_test))
        if run_scores:
            sizes.append(k)
            scores.append(float(np.mean(run_scores)))
    picture_more_data(sizes, scores)

    # ---------------- STEP 7: play ----------------
    banner(7, "Try it yourself")
    demo = ["I love it, fantastic quality!", "This is the worst thing I ever bought",
            "Arrived on tuesday in a blue box"]

    def predict(sentence):
        vec = vectorizer.transform([clean_text(sentence)])
        proba = model.predict_proba(vec)[0]
        best = int(np.argmax(proba))
        print(f"  \"{sentence}\"\n     -> AI says: {classes[best].upper()}  (confidence {proba[best] * 100:.0f}%)")

    print("\n  Some examples:")
    for s in demo:
        predict(s)
    if not ARGS.no_interactive:
        print("\n  Now you try! Type a review and press Enter. Press Enter on an empty line to quit.")
        while True:
            try:
                s = input("\n  Your review> ").strip()
            except (EOFError, KeyboardInterrupt):
                break
            if not s:
                break
            predict(s)

    print("\n  Done! Your pictures and the messy CSV are in the folder:", OUT.resolve())
    print("  Tip: run it again after editing the settings in the code and watch what changes.\n")


if __name__ == "__main__":
    main()
