"""
data_generator.py
Generates synthetic mess feedback data and stores it in a SQLite database.
Uses weighted probabilities to simulate realistic feedback patterns.
"""

import sqlite3
import random

def generate_data(n=500, db_name="mess_feedback.db"):
    conn = sqlite3.connect(db_name)
    cur = conn.cursor()

    cur.execute("""
        CREATE TABLE IF NOT EXISTS mess_feedback (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            Food_Quality TEXT,
            Cleanliness TEXT,
            Menu_Variety TEXT,
            Waiting_Time_Rating TEXT,
            Staff_Behavior TEXT,
            Overall_Satisfaction TEXT,
            created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
        )
    """)

    # Check if data already exists to avoid duplicates on re-run
    cur.execute("SELECT COUNT(*) FROM mess_feedback")
    existing = cur.fetchone()[0]
    if existing > 0:
        print(f"Database already has {existing} records. Appending {n} new records...")

    quality_levels = ["Poor", "Average", "Good"]
    wait_levels = ["Long", "Medium", "Short"]
    staff_levels = ["Bad", "Okay", "Good"]

    rows_inserted = 0
    for _ in range(n):
        food = random.choices(quality_levels, weights=[20, 45, 35])[0]
        clean = random.choices(quality_levels, weights=[15, 40, 45])[0]
        menu = random.choices(quality_levels, weights=[25, 45, 30])[0]
        wait = random.choices(wait_levels, weights=[30, 40, 30])[0]
        staff = random.choices(staff_levels, weights=[20, 40, 40])[0]

        # Weighted satisfaction based on inputs
        score = 0
        score += {"Poor": 0, "Average": 1, "Good": 2}[food] * 2
        score += {"Poor": 0, "Average": 1, "Good": 2}[clean]
        score += {"Poor": 0, "Average": 1, "Good": 2}[menu]
        score += {"Long": 0, "Medium": 1, "Short": 2}[wait]
        score += {"Bad": 0, "Okay": 1, "Good": 2}[staff]

        # Max score = 10, threshold at 5
        noise = random.randint(-1, 1)
        satisfaction = "Satisfied" if (score + noise) >= 5 else "Not Satisfied"

        cur.execute("""
            INSERT INTO mess_feedback (Food_Quality, Cleanliness, Menu_Variety, Waiting_Time_Rating, Staff_Behavior, Overall_Satisfaction)
            VALUES (?, ?, ?, ?, ?, ?)
        """, (food, clean, menu, wait, staff, satisfaction))
        rows_inserted += 1

    conn.commit()
    conn.close()
    print(f"✅ {rows_inserted} records inserted into '{db_name}'")

if __name__ == "__main__":
    generate_data(n=500)
