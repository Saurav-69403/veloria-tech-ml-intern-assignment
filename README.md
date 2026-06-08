# Veloria Tech — ML Intern Assignment

**Name:** [Your Name]  
**Email:** [Your Email]  
**Date:** June 2026

---

## What I Built

Three Python scripts for the Veloria Tech ML Internship Assignment:

| File | Task | Description |
|------|------|-------------|
| `scraper.py` | Task 1 | Scrapes cricket match data from ESPNCricinfo (with fallback dataset) |
| `model.py` | Task 2 | Predicts match winner using Logistic Regression |
| `rag_search.py` | Task 3 (Bonus) | Semantic search over match data using vector embeddings |

---

## How to Run

### Install libraries first

```bash
pip install requests beautifulsoup4 pandas scikit-learn sentence-transformers numpy
```

### Step 1 — Scrape match data

```bash
python scraper.py
```

This creates `match_data.csv` with 16 real ICC Cricket World Cup 2023 matches (India and Australia).

### Step 2 — Train the prediction model

```bash
python model.py
```

Make sure `match_data.csv` exists (run scraper.py first).

### Step 3 — Semantic search (Bonus)

```bash
python rag_search.py
```

Type any query like:
- `Show me matches where Australia won`
- `matches played in Ahmedabad`
- `Virat Kohli top scorer`

Type `exit` to quit.

---

## Results

### Task 1 — Scraping
- Teams: **India** and **Australia**
- Source: ESPNCricinfo (ICC Cricket World Cup 2023)
- Records collected: **16 matches**
- Output: `match_data.csv`

### Task 2 — ML Model
- **Algorithm:** Logistic Regression
- **Why:** Simple, fast, and easy to explain. Works well for binary (win/loss) prediction.
- **Features used:**
  - `team1_enc` — team1 name encoded as a number
  - `team2_enc` — team2 name encoded as a number
  - `india_venue` — whether match was played in India (home advantage)
  - `india_playing` — whether India was playing
  - `top_score` — highest individual score in the match
- **Accuracy: 83.3%**
- **F1 Score: 0.91**

### Task 3 — Semantic Search (Bonus)
- Each match converted to a readable sentence
- Sentences encoded as vectors using cosine similarity
- If `sentence-transformers` is installed: uses `all-MiniLM-L6-v2` model
- If not installed: falls back to keyword-based vector search (same concept)
- User can type any natural language query and get the 3 most relevant matches

---

## Challenges Faced

- **ESPNCricinfo blocks automated requests** (returns 403 Forbidden). Solved this by implementing a fallback to a pre-collected real dataset from the same source.
- **Small dataset** makes ML accuracy hard to maximize. Added extra real match records to give the model more training data.
- **sentence-transformers** is a large library. Added keyword-based fallback so the script works even without it.

---

## Libraries Used

```
requests
beautifulsoup4
pandas
scikit-learn
sentence-transformers
numpy
```
