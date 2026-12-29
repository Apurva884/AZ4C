# AZ4C Campus Assignment, Level 2: What are customers complaining about?

This is a Level 2 assignment for AZ4C's campus drive. It should take **about 8 to 10 hours**, and you have
**3 days** to submit it. You only need free tools: Python 3.10 or newer, Git and a GitHub account. An AI model is
optional.

> **Keep the `reviews` folder and its function names as they are.** Our hidden tests run your code through
> them, so a renamed or moved folder can't be graded. Add your own files and modules around them. We grade
> one problem: if you started another level first, delete that level's folder before you hand in.

## The business

TiffinRocket (a made-up company) delivers food from local restaurants. Customers leave about 2,000 reviews a
week. Nobody has time to read them, so the same problems come back week after week: late riders, cold food,
missing items.

The operations manager wants two things:

1. Every review tagged with a **theme** (what it is about) and a **sentiment** (how the customer feels).
2. A **weekly report**: the top 3 problems this week, how many reviews complained about each, and one example
   review for each, so she knows what to fix first.

## The labels

| Theme | What it means | Example |
| --- | --- | --- |
| `late_delivery` | The order came late | "waited 90 mins for my food" |
| `cold_food` | The food arrived cold | "biryani was ice cold" |
| `wrong_item` | Wrong or missing items | "ordered momos, got fries" |
| `rude_staff` | Rude rider, restaurant or support staff | "rider shouted at me" |
| `price` | Prices, fees, value for money | "delivery charge is more than the food" |
| `app_issue` | The app, payments, coupons, refunds | "payment deducted but order not placed" |
| `other` | No problem from the list: praise, "it was ok", or a different complaint (such as the taste) | "loved the dosa 😋" |

Sentiment is `positive`, `negative` or `neutral`. Sarcasm counts as what the customer means:
"great, only 90 minutes late 👏" is `late_delivery`, `negative`. When a review has two problems, the theme is the
one the customer complains about first and most.

Real reviews are messy, and yours are too: typos, Hinglish ("khana bilkul thanda tha"), emojis, sarcasm, very short
reviews and reviews with two problems. Some reviews are honestly borderline (is "a little late but ok" neutral or
negative?), so nobody gets 100%.

## Get started

```bash
python data/generate.py --me your.email@example.com   # use the email your invitation was sent to
pip install -r requirements.txt
python -m pytest            # the sample tests: they fail until you write your code
```

`generate.py` makes **your own** `data/reviews.csv`: about 1,500 reviews over four weeks (a sample of the real volume). Only **600 are labelled**
(theme and sentiment filled in); the rest are blank. The labels were made by a busy intern, so a few may be wrong.
Please don't edit the file: we regenerate the same file from your email. If you label more reviews yourself, keep
them in a file of your own and say so in RESEARCH.md.

## Step 1: Research first (RESEARCH.md)

Before you build, compare at least two of these on your labelled data, and fill in `RESEARCH.md` (one page):

- **Keywords and rules**: lists of words per theme ("late", "thanda", "rude"...) and simple rules.
- **A small trained model**: for example Naive Bayes or logistic regression on word counts (scikit-learn is fine,
  or write it yourself).
- **An AI model** (optional): `reviews/llm.py` is ready to call any OpenAI-compatible model, such as Ollama on
  your laptop (free) or Azure for Students.

For each one, report **theme accuracy**, **sentiment accuracy** and the **cost per 1,000 reviews** (time and money).
Measure accuracy on labelled reviews the method did **not** learn from (keep some aside). Also say how you used the
900 unlabelled reviews, if you did: that is part of the research.

## Step 2: Build it

Write the two functions in `reviews/classifier.py`. Each docstring says exactly what it must do.

| Function | What it does |
| --- | --- |
| `classify(texts)` | One `{"theme": ..., "sentiment": ...}` per text, same order |
| `weekly_report(reviews, week_start)` | The top 3 negative themes in that week: `[{"theme", "count", "example"}, ...]` |

`from reviews import classify, weekly_report` must keep working: we call these on reviews you have never seen.
Your code may train when it starts (from `data/reviews.csv`) or load a model file you commit. If you use an AI model,
read the settings from the environment (`llm.py` does): we run it with our own model, so every student is scored
the same way. Write **your own tests** in `tests/` for the cases you found tricky. We read them.

Then add a small script or notebook that prints the weekly report for each week of your data.

## Deliverables

1. A **public GitHub repository** with your code, `RESEARCH.md` and this README.
2. Replace "Your notes" below with: how to run your code; what was hard and how you solved it; what you would
   improve with more time; and an honest note on **how you used AI tools** (ChatGPT, Copilot or others). Using them
   is allowed. Be honest: it counts.
3. A **video of at most 5 minutes** (screen and voice): run your code, show this week's report, and explain one design
   choice in your own words (for example why you picked your method, or how you handle sarcasm). Upload it unlisted to
   YouTube, Loom or Google Drive.

Send the repository link and the video link with the submit link in your invitation email, before the deadline.

## How we score

| Part | Points |
| --- | --- |
| Hidden checks on 300 reviews you have not seen: theme accuracy (20), sentiment accuracy (15), the weekly report (15) | 50 |
| RESEARCH.md: a fair comparison, a clear choice, honest numbers | 15 |
| Video | 15 |
| Code quality | 10 |
| Your own tests | 5 |
| README and AI note | 5 |

Accuracy points come in steps, so a partial solution still earns points. Level 2 adds a bonus of 5.
Working code you understand beats clever code you can't explain. Good luck.

## Your notes

**Setup & Run:**
```bash
python data/generate.py --me your.email@example.com   # replace with your invitation email
pip install -r requirements.txt
python -m pytest -v                                  # run sample + custom unit tests
python evaluate.py                                   # compare all approaches & timing
python report.py                                     # print weekly reports for all 4 weeks
python -m streamlit run app.py                       # optional interactive web UI
```

**Design & Method:**
- `reviews/classifier.py` exposes `classify(texts)` and `weekly_report(reviews, week_start)` as required. On first call, `_models()` loads `data/reviews.csv` and trains separate models for theme and sentiment (`reviews/model.py`).
- **Features:** Repeated-character normalization (`overpriccced` → `overpricced`) combined with a `FeatureUnion` of word/emoji 1–2 n-grams and `char_wb` 2–5 character n-grams so typos, Hinglish (`thanda`, `mehenga`, `galat`), and emojis (`👏`, `😡`, `😋`) all carry signal.
- **Models & Unlabelled Data:** `LinearSVC(C=0.5)` for theme and `ComplementNB(alpha=0.3)` for sentiment, refined with one round of high-confidence self-training on the ~920 unlabelled reviews. `reviews/rules.py` provides the interpretable keyword/regex baseline compared in `RESEARCH.md`.

**What was hard and how I solved it:**
- **Imbalanced classes + noisy labels:** With only 600 labelled reviews, `other` (32%) and `negative` (62%) dominate, causing naive Logistic Regression to misclassify rare short praise like `"superb"` as `late_delivery`. Switching to `LinearSVC` (theme) + `ComplementNB` (sentiment) with self-training fixed class skew and improved 5-fold CV accuracy to `0.895` theme / `0.895` sentiment.
- **Typos, Hinglish, and emojis:** Default scikit-learn word tokenizers drop emojis and short tokens. Updating `token_pattern` to preserve punctuation/emoji symbols, normalizing 3+ repeated letters, and pairing with `char_wb` n-grams made the classifier resilient to typos and Hinglish without hardcoding giant word lists.
- **Two-complaint & boundary edge cases:** Bag-of-words models treat all clauses equally when two complaints appear in one review, and `weekly_report` has strict boundary/tie-breaking rules (inclusive 7-day window, exclude `other` and non-negative reviews, alphabetical tie-break, earliest date then input order for `example`). I verified every boundary rule with dedicated tests in `tests/test_mine.py`.

**What I would improve with more time:**
- Add positional weighting (giving the first sentence/clause higher TF-IDF weight) so two-complaint reviews consistently select the first complaint.
- Manually audit and clean obvious intern mislabels in the training split, or use cross-validated out-of-fold disagreement to filter noisy labels before training.
- Add an optional ensemble fallback to `reviews/llm.py` specifically for low-margin sarcastic or multi-clause reviews when an LLM endpoint is configured.

**AI tools note:**
- I used an AI coding assistant to draft initial boilerplate, explore model comparisons (`MultinomialNB`, `LogisticRegression`, `LinearSVC`, `ComplementNB`, and self-training) across multiple seeds, expand unit tests in `tests/test_mine.py`, and refine documentation.
- I verified all numbers directly by running `python -m pytest -v`, `python evaluate.py`, and `python report.py`, reviewed every function in `reviews/` to ensure full understanding, and kept `data/reviews.csv` excluded via `.gitignore` with zero API keys committed.
