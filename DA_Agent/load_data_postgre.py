
import json
import psycopg2
from datetime import datetime

# === PostgreSQL connection setup ===
conn = psycopg2.connect(
    dbname="postgres",
    user="postgres",
    password="Mahfooj@5335",
    host="localhost",
    port="5432"
)
cur = conn.cursor()

# === Utility function to clean values ===
def clean(value):
    if isinstance(value, str) and value.strip().lower() in ["not available", "n/a", "na", "none", ""]:
        return None
    return value

# === Load JSON file ===
file_path = r"C:\Users\Mahfooj ali\OneDrive\Desktop\DA_Agent\all_6000_users_game_perception_split.json"
with open(file_path, 'r', encoding='utf-8') as f:
    json_data = json.load(f)

# === Loop through users and insert data ===
for user_entry in json_data["users"]:
    user_id = user_entry["USER_REF_ID"]
    for entry in user_entry["data"]:
        # Fix incorrect key name if present
        if "total_active_duration(mins)" in entry:
            entry["total_active_duration_mins"] = entry.pop("total_active_duration(mins)")

        # Sanitize all fields
        cleaned = {k: clean(v) for k, v in entry.items()}

        # Ensure all required fields exist (avoid KeyErrors)
        required_fields = [
            "date", "total_games", "net_wins", "total_active_duration_mins", "win_ratio",
            "max_consecutive_wins", "max_consecutive_losses", "avg_games_per_hour_after_win",
            "avg_games_per_hour_after_loss", "user_top_up", "bonus_top_up", "total_redeem_amount",
            "avg_bet_after_win", "avg_bet_after_loss", "opening_balance", "closing_balance",
            "avg_consecutive_wins_before_redeem", "avg_consecutive_losses_before_redeem",
            "avg_games_per_hour_at_low_balance", "games_ratio_after_and_before_adding_cash"
        ]
        for field in required_fields:
            cleaned.setdefault(field, None)

        # Insert into PostgreSQL
        cur.execute("""
            INSERT INTO user_metrics (
                user_ref_id, date, total_games, net_wins, total_active_duration_mins,
                win_ratio, max_consecutive_wins, max_consecutive_losses,
                avg_games_per_hour_after_win, avg_games_per_hour_after_loss,
                user_top_up, bonus_top_up, total_redeem_amount,
                avg_bet_after_win, avg_bet_after_loss,
                opening_balance, closing_balance,
                avg_consecutive_wins_before_redeem, avg_consecutive_losses_before_redeem,
                avg_games_per_hour_at_low_balance, games_ratio_after_and_before_adding_cash
            ) VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
        """, (
            user_id,
            cleaned["date"],
            cleaned["total_games"],
            cleaned["net_wins"],
            cleaned["total_active_duration_mins"],
            cleaned["win_ratio"],
            cleaned["max_consecutive_wins"],
            cleaned["max_consecutive_losses"],
            cleaned["avg_games_per_hour_after_win"],
            cleaned["avg_games_per_hour_after_loss"],
            cleaned["user_top_up"],
            cleaned["bonus_top_up"],
            cleaned["total_redeem_amount"],
            cleaned["avg_bet_after_win"],
            cleaned["avg_bet_after_loss"],
            cleaned["opening_balance"],
            cleaned["closing_balance"],
            cleaned["avg_consecutive_wins_before_redeem"],
            cleaned["avg_consecutive_losses_before_redeem"],
            cleaned["avg_games_per_hour_at_low_balance"],
            cleaned["games_ratio_after_and_before_adding_cash"]
        ))

# === Commit and close connection ===
conn.commit()
cur.close()
conn.close()

print("✅ Data inserted successfully.")
