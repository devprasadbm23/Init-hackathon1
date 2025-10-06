# save as fix_db.py and run it once
import sqlite3

conn = sqlite3.connect('database.db')
c = conn.cursor()

# Add missing columns to patients table
try:
    c.execute("ALTER TABLE patients ADD COLUMN blood_type TEXT DEFAULT 'Not set'")
except: pass

try:
    c.execute("ALTER TABLE patients ADD COLUMN due_date TEXT DEFAULT 'Not set'")
except: pass

try:
    c.execute("ALTER TABLE patients ADD COLUMN weeks_pregnant INTEGER DEFAULT 0")
except: pass

# Create gestational_predictions table
c.execute('''CREATE TABLE IF NOT EXISTS gestational_predictions (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    patient_id INTEGER,
    age REAL,
    bmi REAL,
    blood_sugar REAL,
    pre_existing_conditions INTEGER,
    gravidity INTEGER,
    parity INTEGER,
    prediction TEXT,
    prediction_date TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
    FOREIGN KEY (patient_id) REFERENCES patients(id)
)''')

conn.commit()
conn.close()
print("Database fixed successfully!")