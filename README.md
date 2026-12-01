# 🌱 Sprout

**Watch an AI grow from messy data — one visual step at a time.**

Sprout is a single Python file that shows you, with real code and pictures, how an AI learns from data: how raw data is **cleaned**, how it gets **labeled**, how a model is **trained**, and how we **test** it. Nothing is hidden — every step is printed in plain English and drawn as a picture.

The AI in this project reads a product review and decides: **positive** or **negative**.

---

## What you will learn

| Step | What happens | Why it matters |
|------|--------------|----------------|
| 1. Raw data | A deliberately messy CSV is created (empty rows, duplicates, HTML, SHOUTING, 6 spellings of "positive") | Real data is always messy |
| 2. Cleaning | Remove empty rows, strip HTML/links, fix capitals and spaces, fix label spellings, drop duplicates | *Garbage in, garbage out* |
| 3. Labeling | Humans labeled most rows; simple rules guess the missing ones (**weak labeling**) | AI learns from examples *with answers* |
| 4. Numbers | Words become numbers with **TF-IDF**; data splits into a study pile and an exam pile | Computers only understand numbers |
| 5. Training | A **logistic regression** model learns a weight for every word | This *is* "learning" |
| 6. Testing | The AI takes an exam on reviews it has never seen | Proves it really learned |
| 7. Play | Type your own review and see the AI's answer | Fun, and builds intuition |

---

## Setup (one time)

You need **Python 3.9 or newer**. Check it:

```bash
python --version
```

(On Mac/Linux, use `python3` instead of `python` everywhere below.)

Install the four libraries Sprout uses:

```bash
pip install -r requirements.txt
```

Or without the file:

```bash
pip install pandas numpy scikit-learn matplotlib
```

## Run it

Open a terminal inside the `sprout` folder and run:

```bash
python sprout.py
```

What to expect:

1. Text explains each step in the terminal.
2. A **picture window** opens after steps 1, 2, 3 and 6. Look at it, then **close the window** to continue.
3. At the end, type your own reviews. Press **Enter on an empty line** to quit.

### Options

```bash
python sprout.py --no-show          # save pictures to a folder, don't open windows
python sprout.py --no-interactive   # skip the "type your own review" part
python sprout.py --no-show --no-interactive   # fully automatic
```

## What gets created

Everything goes into a folder called `sprout_output/`:

- `raw_reviews.csv` — the messy data. **Open it in Excel!** Look at the mess yourself.
- `1_raw_problems.png` — what's wrong with the raw data
- `2_cleaning.png` — rows left after each cleaning step + before/after text
- `3_labeling.png` — human labels vs rule labels, and the rule labeler's report card
- `4_what_ai_learned.png` — exam results and the words the AI learned to care about
- `5_more_data_helps.png` — accuracy grows as the AI sees more examples

---

## Key ideas in simple words

- **Training data**: examples with the right answer attached. The AI studies these.
- **Label**: the right answer for one example (here: positive or negative).
- **Data cleaning**: fixing or removing broken, duplicate, or inconsistent data.
- **Weak labeling**: using quick rules to label lots of data cheaply. Less accurate than humans, but fast.
- **Features**: the numbers we give the AI (here, TF-IDF word scores).
- **Train/test split**: the AI studies the *train* pile and is graded on the *test* pile. Grading on data it already saw would be cheating.
- **Accuracy**: percent of exam answers the AI got right.
- **Confidence**: how sure the AI is about one answer.

## Things to try (this is where you really learn)

1. **Skip a cleaning step.** In `sprout.py`, comment out `df = df.drop_duplicates(...)`. What changes in the exam?
2. **Break the labels.** Raise the human-mistake chance `0.04` in `make_messy_dataset` to `0.3`. Watch accuracy drop — bad labels hurt!
3. **Less data.** Change `n=500` to `n=60`. Look at Picture 5 again.
4. **Tricky sentences.** Type `not good at all` or `I don't love it`. Does the AI get fooled? Why?
5. **Edit the rule labeler.** Add or remove words in `GOOD_WORDS` / `BAD_WORDS` and check its report card in Picture 3.

## Troubleshooting

| Problem | Fix |
|---------|-----|
| `ModuleNotFoundError: No module named 'pandas'` | Run `pip install -r requirements.txt` |
| `pip` not found | Try `python -m pip install -r requirements.txt` |
| No picture windows appear | Run with `--no-show` and open the PNG files in `sprout_output/` |
| Program seems stuck | A picture window is open — close it to continue |

## Honest limits

Sprout's data is **made up** (generated from templates) so that it runs anywhere with no downloads. That makes the AI's score look better than it would on real reviews. The *process* is the real thing: the same steps (look, clean, label, split, train, test) are used in real AI projects.

---

Made for learning. Have fun growing your first AI. 🌱
