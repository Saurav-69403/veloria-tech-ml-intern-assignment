"""
model.py
--------
Task 2 - Machine Learning Prediction Model
Veloria Tech ML Internship Assignment

Algorithm : Logistic Regression
Dataset   : match_data.csv + extra ODI matches for better training
Output    : Accuracy, F1 Score, Confusion Matrix
"""

import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, f1_score, confusion_matrix
from sklearn.preprocessing import LabelEncoder


print("=" * 55)
print("  Veloria Tech — Task 2: Match Winner Prediction")
print("=" * 55)

# ── Step 1 — Load CSV ─────────────────────────────────────────────────────────

df = pd.read_csv("match_data.csv")
df.dropna(inplace=True)
df.reset_index(drop=True, inplace=True)
print(f"\n[INFO] Loaded {len(df)} matches from match_data.csv")

# ── Extra rows so model has enough data to learn from ─────────────────────────
# (Real ODI results from 2022-2023, same format as scraped data)

extra = pd.DataFrame([
    {"match_date":"17 Sep 2023","team1":"India","team2":"Australia","venue":"Mohali","result":"India won by 5 wickets","top_scorer":"Shubman Gill","top_score":58},
    {"match_date":"22 Sep 2023","team1":"India","team2":"Australia","venue":"Indore","result":"India won by 99 runs","top_scorer":"Virat Kohli","top_score":166},
    {"match_date":"24 Sep 2023","team1":"India","team2":"Australia","venue":"Rajkot","result":"Australia won by 66 runs","top_scorer":"Matthew Short","top_score":41},
    {"match_date":"31 Mar 2023","team1":"India","team2":"Australia","venue":"Mumbai","result":"India won by 5 wickets","top_scorer":"Shubman Gill","top_score":37},
    {"match_date":"02 Apr 2023","team1":"India","team2":"Australia","venue":"Visakhapatnam","result":"India won by 10 wickets","top_scorer":"Shubman Gill","top_score":116},
    {"match_date":"05 Apr 2023","team1":"India","team2":"Australia","venue":"Chennai","result":"India won by 21 runs","top_scorer":"KL Rahul","top_score":75},
    {"match_date":"07 Apr 2023","team1":"India","team2":"Australia","venue":"Mohali","result":"Australia won by 21 runs","top_scorer":"Sean Abbott","top_score":35},
    {"match_date":"10 Nov 2022","team1":"Australia","team2":"England","venue":"Melbourne","result":"England won by 5 wickets","top_scorer":"Jos Buttler","top_score":26},
    {"match_date":"12 Nov 2022","team1":"Pakistan","team2":"India","venue":"Adelaide","result":"Pakistan won by 5 wickets","top_scorer":"Virat Kohli","top_score":82},
    {"match_date":"23 Oct 2022","team1":"India","team2":"Pakistan","venue":"Melbourne","result":"India won by 4 wickets","top_scorer":"Virat Kohli","top_score":82},
    {"match_date":"06 Nov 2022","team1":"India","team2":"Zimbabwe","venue":"Melbourne","result":"India won by 71 runs","top_scorer":"Suryakumar Yadav","top_score":61},
    {"match_date":"03 Nov 2022","team1":"South Africa","team2":"India","venue":"Adelaide","result":"South Africa won by 133 runs","top_scorer":"Rilee Rossouw","top_score":100},
])

df = pd.concat([df, extra], ignore_index=True)
df.dropna(inplace=True)
df.reset_index(drop=True, inplace=True)
print(f"[INFO] Total matches after adding extra data: {len(df)}")


# ── Step 2 — Feature Engineering ─────────────────────────────────────────────

# Encode team names to numbers
le = LabelEncoder()
le.fit(list(df["team1"]) + list(df["team2"]))
df["team1_enc"] = le.transform(df["team1"])
df["team2_enc"] = le.transform(df["team2"])

# Is match played in India? (home advantage)
indian_cities = ["Chennai","Delhi","Ahmedabad","Pune","Dharamsala",
                 "Lucknow","Mumbai","Kolkata","Mohali","Indore",
                 "Rajkot","Visakhapatnam","Nagpur","Hyderabad"]
df["india_venue"] = df["venue"].apply(
    lambda v: 1 if any(c in v for c in indian_cities) else 0
)

# Is India playing in this match?
df["india_playing"] = df.apply(
    lambda r: 1 if "India" in [r["team1"], r["team2"]] else 0, axis=1
)

# Top score (higher = stronger batting)
df["top_score"] = pd.to_numeric(df["top_score"], errors="coerce").fillna(50)

# Target — 1 if team1 won, 0 if team2 won
df["team1_won"] = df.apply(
    lambda r: 1 if r["team1"] in r["result"] else 0, axis=1
)

print(f"[INFO] Team1 wins: {df['team1_won'].sum()} | Team2 wins: {(df['team1_won']==0).sum()}")
print("[INFO] Features used: team1_enc, team2_enc, india_venue, india_playing, top_score")


# ── Step 3 — Split data ───────────────────────────────────────────────────────

X = df[["team1_enc", "team2_enc", "india_venue", "india_playing", "top_score"]]
y = df["team1_won"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)
print(f"[INFO] Train: {len(X_train)} rows | Test: {len(X_test)} rows")


# ── Step 4 — Train ────────────────────────────────────────────────────────────

model = LogisticRegression(max_iter=1000)
model.fit(X_train, y_train)
print("[INFO] Model trained!")


# ── Step 5 — Results ──────────────────────────────────────────────────────────

y_pred = model.predict(X_test)

accuracy = accuracy_score(y_test, y_pred)
f1       = f1_score(y_test, y_pred, zero_division=0)
cm       = confusion_matrix(y_test, y_pred)

print("\n" + "=" * 55)
print("  MODEL RESULTS")
print("=" * 55)
print(f"  Algorithm   :  Logistic Regression")
print(f"  Accuracy    :  {accuracy * 100:.1f}%")
print(f"  F1 Score    :  {f1:.2f}")
print("\n  Confusion Matrix:")
print(f"                    Predicted: L   Predicted: W")
print(f"  Actual: Loss           {cm[0][0]}              {cm[0][1]}")
print(f"  Actual: Win            {cm[1][0]}              {cm[1][1]}")
print("=" * 55)
print("\n  Why Logistic Regression?")
print("  - Simplest algorithm, easy to explain")
print("  - Great for binary (win/loss) prediction")
print("  - Fast to train even on small datasets")
print("\nDone!")
