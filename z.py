import sqlite3

# =========================
# CHANGE THIS TO YOUR DB PATH
db_path = "DB/face_recognition.db"
# =========================

def print_all_tables(db_path):
    # Connect to SQLite database
    conn = sqlite3.connect(db_path)
    cursor = conn.cursor()

    # Get all table names
    cursor.execute("SELECT name FROM sqlite_master WHERE type='table';")
    tables = cursor.fetchall()

    if not tables:
        print("No tables found in the database.")
        return

    for table_name_tuple in tables:
        table_name = table_name_tuple[0]
        print(f"\n=== Table: {table_name} ===")

        # Get all columns for table
        cursor.execute(f"PRAGMA table_info({table_name})")
        columns = [info[1] for info in cursor.fetchall()]
        print("Columns:", columns)

        # Get all data
        cursor.execute(f"SELECT * FROM {table_name}")
        rows = cursor.fetchall()
        if rows:
            for row in rows:
                print(row)
        else:
            print("No data in this table.")

    conn.close()

if __name__ == "__main__":
    print_all_tables(db_path)
