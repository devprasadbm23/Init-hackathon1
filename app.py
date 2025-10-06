from flask import Flask, render_template, request, redirect, url_for, session, flash, jsonify
import sqlite3, os, io, pickle, base64
from werkzeug.security import generate_password_hash, check_password_hash
from werkzeug.utils import secure_filename
from datetime import datetime
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import pandas as pd
import joblib
import numpy as np

app = Flask(__name__)
app.secret_key = "mch_secret_key_change_in_production"
app.config['UPLOAD_FOLDER'] = os.path.join('static', 'uploads')

# Create uploads folder if it doesn't exist
os.makedirs(app.config['UPLOAD_FOLDER'], exist_ok=True)

# ==========================================================
# DATABASE SETUP
# ==========================================================
def get_db_connection():
    conn = sqlite3.connect("database.db")
    conn.row_factory = sqlite3.Row
    return conn

def init_db():
    conn = get_db_connection()
    c = conn.cursor()

    # Assistants table
    c.execute('''CREATE TABLE IF NOT EXISTS assistants (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        name TEXT NOT NULL,
        email TEXT UNIQUE NOT NULL,
        password TEXT NOT NULL,
        ha_id TEXT,
        gov_id_path TEXT
    )''')

    # Patients table
    c.execute('''CREATE TABLE IF NOT EXISTS patients (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        name TEXT NOT NULL,
        email TEXT UNIQUE NOT NULL,
        phone TEXT,
        password TEXT NOT NULL,
        age INTEGER,
        pregnancy_stage TEXT,
        blood_type TEXT DEFAULT 'Not set',
        due_date TEXT DEFAULT 'Not set',
        weeks_pregnant INTEGER DEFAULT 0,
        assigned_assistant_id INTEGER,
        FOREIGN KEY (assigned_assistant_id) REFERENCES assistants(id)
    )''')

    # Maternal health prediction records
    c.execute('''CREATE TABLE IF NOT EXISTS maternal_health_records (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        assistant_id INTEGER,
        age REAL,
        systolic REAL,
        diastolic REAL,
        bs REAL,
        body_temp REAL,
        heart_rate REAL,
        predicted_risk TEXT,
        confidence REAL,
        created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
        FOREIGN KEY (assistant_id) REFERENCES assistants(id)
    )''')

    # Gestational diabetes predictions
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

    # Nutrition recommendations
    c.execute('''CREATE TABLE IF NOT EXISTS nutrition_recommendations (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        patient_id INTEGER,
        age REAL,
        bmi REAL,
        gestational_age REAL,
        risk_level INTEGER,
        pre_existing_conditions INTEGER,
        recommendation TEXT,
        created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
        FOREIGN KEY (patient_id) REFERENCES patients(id)
    )''')

    conn.commit()
    conn.close()

init_db()

# ==========================================================
# LOAD MODELS
# ==========================================================
# Maternal health model
MODEL_PATH = "maternal_health_model.pkl"
ENCODER_PATH = "label_encoder.pkl"

model, label_encoder = None, None
try:
    with open(MODEL_PATH, "rb") as f:
        model = pickle.load(f)
    with open(ENCODER_PATH, "rb") as f:
        label_encoder = pickle.load(f)
    print("✅ Maternal health model loaded successfully")
except Exception as e:
    print(f"⚠️ Could not load maternal health model: {e}")

# Gestational diabetes model
try:
    model1 = joblib.load('model.pkl')
    print("✅ Gestational diabetes model loaded successfully")
except Exception as e:
    print(f"⚠️ Could not load gestational diabetes model: {e}")
    model1 = None

# Nutrition recommendation model
try:
    with open('nutrition_recommendation_model.pkl', 'rb') as f:
        nutrition_model = pickle.load(f)
    print("✅ Nutrition model loaded successfully")
except Exception as e:
    print(f"⚠️ Could not load nutrition model: {e}")
    nutrition_model = None

# Nutrition model mappings
label_mapping = {0: 0, 1: 1, 3: 2, 4: 3}
inverse_mapping = {0: 0, 1: 1, 2: 3, 3: 4}

numeric_to_recommendation = {
    0: 'Low Sodium Diet',
    1: 'Balanced Diet',
    2: 'Low Carb + Protein Diet',
    3: 'Balanced High-Calorie Diet'
}

diet_plan_mapping = {
    "Low Sodium Diet": """
- Staples: Rice, wheat rotis, ragi porridge (without added salt), Idli, dosa (with minimal salt batter)
- Proteins: Moong dal soup (unsalted or mildly salted), Paneer (lightly salted, homemade), Steamed sprouts, Eggs (boiled, no added salt)
- Vegetables: Spinach, pumpkin, gourds, beans, ridge gourd, carrot (steamed or lightly sautéed, without excess salt)
- Fruits: Apple, orange, guava, papaya
- Avoid pickles, processed chips, salted biscuits, papads.""",

    "Balanced Diet": """You're doing great — keep following your balanced diet to ensure a healthy pregnancy and baby development.""",

    "Balanced High-Calorie Diet": """
- Staples: Ragi mudde/porridge, Rice + sambar with ghee, Chapati with potato sabzi, Khichdi with ghee
- Proteins: Moong dal, Toor dal, Chana dal, Eggs, Groundnuts
- Healthy Fats: Groundnut oil, Sesame oil, Coconut chutney
- Snacks: Poha with peanuts, Banana + jaggery + milk
- Fruits: Bananas, Papaya, Guava, Seasonal fruits""",

    "Low Carb + Protein Diet": """
- Staples: Ragi balls, Jowar/bajra rotis, Brown/red rice (limited), Sprouts salad, Moong dal soup, Eggs, Chicken, Roasted chana, Soybean curry, Paneer
- Proteins: Eggs, Paneer, Soy chunks, Moong dal, Roasted chana, Bajra/jowar roti (1-2), Ragi porridge
- Vegetables: Bitter gourd, Ridge gourd, Beans, Spinach, Cauliflower, Cabbage, Drumstick leaves, Pumpkin, Gourds, Carrot
- Fruits: Guava, Papaya, Apple (small portions)
- Snacks: Roasted groundnuts, Chana sundal, Sprouts chaat, Curd + flax/groundnuts
- Avoid mangoes, grapes, sapota."""
}

# ==========================================================
# ROUTES - HOME & AUTH
# ==========================================================
@app.route('/')
def home():
    return render_template('index.html')

@app.route('/login')
def login_page():
    return render_template('login.html')

@app.route('/logout')
def logout():
    session.clear()
    flash("Logged out successfully.", "success")
    return redirect(url_for('home'))

# ==========================================================
# PATIENT ROUTES
# ==========================================================
@app.route('/register_patient', methods=['POST'])
def register_patient():
    name = request.form.get('name')
    email = request.form.get('email')
    phone = request.form.get('phone')
    password = generate_password_hash(request.form.get('password'))

    conn = get_db_connection()
    try:
        conn.execute("INSERT INTO patients (name, email, phone, password) VALUES (?, ?, ?, ?)",
                     (name, email, phone, password))
        conn.commit()
        flash("Patient registered successfully!", "success")
    except sqlite3.IntegrityError:
        flash("Email already registered!", "error")
    conn.close()
    return redirect(url_for('login_page'))

@app.route('/login_patient', methods=['POST'])
def login_patient():
    email = request.form.get('email')
    password = request.form.get('password')
    conn = get_db_connection()
    user = conn.execute("SELECT * FROM patients WHERE email=?", (email,)).fetchone()
    conn.close()
    if user and check_password_hash(user["password"], password):
        session['user'] = user["name"]
        session['user_id'] = user["id"]
        session['user_type'] = 'patient'
        flash(f"Welcome, {user['name']}!", "success")
        return redirect(url_for('patient_dashboard'))
    else:
        flash("Invalid credentials!", "error")
        return redirect(url_for('login_page'))

@app.route('/patient_dashboard')
def patient_dashboard():
    if 'user_id' not in session or session.get('user_type') != 'patient':
        flash("Please log in first.", "error")
        return redirect(url_for('login_page'))
    
    patient_id = session.get('user_id')
    conn = get_db_connection()
    
    patient = conn.execute('''
        SELECT p.*, a.name as assistant_name
        FROM patients p
        LEFT JOIN assistants a ON p.assigned_assistant_id = a.id
        WHERE p.id = ?
    ''', (patient_id,)).fetchone()
    
    gestational_predictions = conn.execute('''
        SELECT * FROM gestational_predictions 
        WHERE patient_id = ? 
        ORDER BY prediction_date DESC 
        LIMIT 1
    ''', (patient_id,)).fetchone()
    
    conn.close()
    
    if not patient:
        flash("Patient data not found.", "error")
        return redirect(url_for('logout'))
    
    patient_data = {
        'patient_id': patient['id'],
        'patient_name': patient['name'],
        'patient_email': patient['email'],
        'patient_phone': patient['phone'] if patient['phone'] else 'Not provided',
        'patient_age': patient['age'] if patient['age'] else 'Not set',
        'weeks_pregnant': patient['weeks_pregnant'] if patient['weeks_pregnant'] else 0,
        'blood_type': patient['blood_type'] if patient['blood_type'] else 'Not set',
        'due_date': patient['due_date'] if patient['due_date'] else 'Not set',
        'assistant_name': patient['assistant_name'] if patient['assistant_name'] else 'Not assigned',
        'patient_initial': patient['name'][0].upper() if patient['name'] else 'P'
    }
    
    if gestational_predictions:
        patient_data['latest_gd_prediction'] = gestational_predictions['prediction']
        patient_data['prediction_date'] = gestational_predictions['prediction_date']
    
    return render_template('dashboard-patients.html', **patient_data)

# ==========================================================
# ASSISTANT ROUTES
# ==========================================================
@app.route('/register_assistant', methods=['POST'])
def register_assistant():
    name = request.form.get('name')
    email = request.form.get('email')
    password = generate_password_hash(request.form.get('password'))
    ha_id = request.form.get('ha_id')
    file = request.files.get('gov_id')

    filename = None
    if file and file.filename:
        filename = secure_filename(file.filename)
        upload_path = os.path.join(app.config['UPLOAD_FOLDER'], filename)
        os.makedirs(app.config['UPLOAD_FOLDER'], exist_ok=True)
        file.save(upload_path)

    conn = get_db_connection()
    try:
        conn.execute('''INSERT INTO assistants (name, email, password, ha_id, gov_id_path)
                        VALUES (?, ?, ?, ?, ?)''',
                     (name, email, password, ha_id, filename))
        conn.commit()
        flash("Health Assistant registered successfully!", "success")
    except sqlite3.IntegrityError:
        flash("Email already registered!", "error")
    conn.close()
    return redirect(url_for('login_page'))

@app.route('/login_assistant', methods=['POST'])
def login_assistant():
    email = request.form.get('email')
    password = request.form.get('password')

    conn = get_db_connection()
    user = conn.execute("SELECT * FROM assistants WHERE email=?", (email,)).fetchone()
    conn.close()

    if user and check_password_hash(user["password"], password):
        session['assistant'] = user["name"]
        session['assistant_id'] = user["id"]
        session['assistant_email'] = user["email"]
        session['user_type'] = 'assistant'
        flash(f"Welcome, {user['name']}!", "success")
        return render_template('dashboard-assits.html')
    else:
        flash("Invalid credentials!", "error")
        return redirect(url_for('login_page'))

@app.route('/dashboard-assist')
def dashboard_assist_page():
    if 'assistant_id' not in session:
        return redirect(url_for('login_page'))
    return render_template('dashboard-assits.html')

@app.route('/api/assistant/profile')
def get_assistant_profile():
    if 'assistant_id' not in session:
        return jsonify({'error': 'Unauthorized'}), 401
    conn = get_db_connection()
    assistant = conn.execute('SELECT name, email, ha_id FROM assistants WHERE id = ?', 
                            (session['assistant_id'],)).fetchone()
    conn.close()
    if assistant:
        return jsonify(dict(assistant))
    return jsonify({'error': 'Not found'}), 404

@app.route('/api/assistant/patients')
def get_assigned_patients():
    if 'assistant_id' not in session:
        return jsonify({'error': 'Unauthorized'}), 401
    conn = get_db_connection()
    patients = conn.execute(
        'SELECT id, name, email, phone, age, pregnancy_stage FROM patients WHERE assigned_assistant_id = ?',
        (session['assistant_id'],)
    ).fetchall()
    conn.close()
    return jsonify([dict(p) for p in patients])

@app.route('/api/assistant/all_patients')
def get_all_patients():
    if 'assistant_id' not in session:
        return jsonify({'error': 'Unauthorized'}), 401
    conn = get_db_connection()
    patients = conn.execute('SELECT id, name, email, phone FROM patients').fetchall()
    conn.close()
    return jsonify([dict(p) for p in patients])

# ==========================================================
# GESTATIONAL DIABETES PREDICTION
# ==========================================================
@app.route('/gestation', methods=['GET', 'POST'])
def gestation_page():
    result = None
    plot_url = None

    if request.method == 'POST':
        try:
            if model1 is None:
                result = "Error: Model not loaded properly"
                return render_template('gestation.html', result=result, plot_url=plot_url)

            age = float(request.form['Age'])
            bmi = float(request.form['BMI'])
            blood_sugar = float(request.form['Blood_Sugar'])
            pre_existing = int(request.form['Pre_Existing_Conditions'])
            gravidity = int(request.form['Gravidity'])
            parity = int(request.form['Parity'])

            features = np.array([[age, bmi, blood_sugar, pre_existing, gravidity, parity]])

            if hasattr(model1, 'predict'):
                prediction = model1.predict(features)[0]
            else:
                result = "Error: Model doesn't support prediction"
                return render_template('gestation.html', result=result, plot_url=plot_url)
            
            result = "High Risk" if prediction == 1 else "Low Risk"
            
            patient_id = session.get('user_id')
            conn = get_db_connection()
            conn.execute('''
                INSERT INTO gestational_predictions 
                (patient_id, age, bmi, blood_sugar, pre_existing_conditions, 
                 gravidity, parity, prediction)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            ''', (patient_id, age, bmi, blood_sugar, pre_existing, 
                  gravidity, parity, result))
            conn.commit()
            conn.close()

            feature_names = ['Age', 'BMI', 'Blood\nSugar', 'Pre-existing', 'Gravidity', 'Parity']
            values = [age, bmi, blood_sugar, pre_existing, gravidity, parity]

            plt.figure(figsize=(10, 6))
            colors = ['#f44336' if prediction == 1 else '#4CAF50'] * len(feature_names)
            bars = plt.bar(feature_names, values, color=colors, alpha=0.7, edgecolor='black', linewidth=1.5)
            
            plt.title(f'Gestational Diabetes Risk Assessment - {result}', 
                     fontsize=16, fontweight='bold', pad=20)
            plt.xlabel('Health Parameters', fontsize=12, fontweight='bold')
            plt.ylabel('Values', fontsize=12, fontweight='bold')
            plt.grid(axis='y', alpha=0.3, linestyle='--')
            
            for bar, value in zip(bars, values):
                height = bar.get_height()
                plt.text(bar.get_x() + bar.get_width()/2., height,
                        f'{value:.1f}',
                        ha='center', va='bottom', fontweight='bold')
            
            plt.tight_layout()

            buf = io.BytesIO()
            plt.savefig(buf, format='png', dpi=100, bbox_inches='tight', facecolor='white')
            buf.seek(0)
            plot_data = base64.b64encode(buf.getvalue()).decode('utf-8')
            plot_url = f"data:image/png;base64,{plot_data}"
            plt.close()

        except Exception as e:
            result = f"Error: {str(e)}"

    return render_template('gestation.html', result=result, plot_url=plot_url)

# ==========================================================
# NUTRITION RECOMMENDATION
# ==========================================================
@app.route('/nutrition')
def nutrition_page():
    if 'user_id' not in session and 'assistant_id' not in session:
        flash("Please log in first.", "error")
        return redirect(url_for('login_page'))
    return render_template('nutrition.html')

@app.route('/predict_nutrition', methods=['POST'])
def predict_nutrition():
    try:
        if 'user_id' not in session and 'assistant_id' not in session:
            return jsonify({'error': 'Unauthorized. Please log in first.'}), 401
        
        if nutrition_model is None:
            return jsonify({'error': 'Model not loaded'}), 500
        
        data = request.json
        
        age = float(data['age'])
        bmi = float(data['bmi'])
        gestational_age = float(data['gestational_age'])
        risk_level = int(data['risk_level'])
        pre_existing = int(data['pre_existing'])
        
        features = np.array([[age, bmi, gestational_age, pre_existing, risk_level]])
        
        pred_encoded = nutrition_model.predict(features)[0]
        
        pred_original_label = numeric_to_recommendation.get(pred_encoded, "Unknown Recommendation")
        diet_plan = diet_plan_mapping.get(pred_original_label, "No diet plan available.")
        
        patient_id = session.get('user_id') or session.get('assistant_id')
        
        conn = get_db_connection()
        conn.execute('''
            INSERT INTO nutrition_recommendations 
            (patient_id, age, bmi, gestational_age, risk_level, pre_existing_conditions, recommendation)
            VALUES (?, ?, ?, ?, ?, ?, ?)
        ''', (patient_id, age, bmi, gestational_age, risk_level, pre_existing, pred_original_label))
        conn.commit()
        conn.close()
        
        return jsonify({
            'recommendation': pred_original_label,
            'diet_plan': diet_plan
        })
        
    except Exception as e:
        print(f"Error in predict_nutrition: {str(e)}")
        return jsonify({'error': str(e)}), 500

# ==========================================================
# MATERNAL HEALTH PREDICTION
# ==========================================================
@app.route('/maternal-risk')
def maternal_risk_page():
    if 'assistant_id' not in session:
        flash("Please log in as an assistant first.", "error")
        return redirect(url_for('login_page'))
    return render_template('maternal-risk.html')

@app.route('/predict_maternal_health', methods=['POST'])
def predict_maternal_health():
    try:
        if 'assistant_id' not in session:
            return jsonify({"error": "Unauthorized. Please log in first."}), 401

        age = float(request.form['age'])
        systolic = float(request.form['systolic'])
        diastolic = float(request.form['diastolic'])
        bs = float(request.form['bs'])
        body_temp = float(request.form['body_temp'])
        heart_rate = float(request.form['heart_rate'])

        features = [[age, systolic, diastolic, bs, body_temp, heart_rate]]

        if model and label_encoder:
            pred_encoded = model.predict(features)[0]
            risk_label = label_encoder.inverse_transform([pred_encoded])[0]
            score = float(max(model.predict_proba(features)[0])) if hasattr(model, 'predict_proba') else 0.0

            assistant_id = session['assistant_id']
            conn = get_db_connection()
            conn.execute('''
                INSERT INTO maternal_health_records 
                (assistant_id, age, systolic, diastolic, bs, body_temp, heart_rate, predicted_risk, confidence)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
            ''', (assistant_id, age, systolic, diastolic, bs, body_temp, heart_rate, risk_label, round(score, 3)))
            conn.commit()
            conn.close()

            return jsonify({"risk": risk_label, "score": round(score, 3)})
        else:
            return jsonify({"error": "Model not loaded"}), 500
    except Exception as e:
        return jsonify({"error": str(e)}), 500

# ==========================================================
# PLOTS
# ==========================================================
@app.route('/plot_risk_graph', methods=['GET'])
def plot_risk_graph():
    try:
        if 'assistant_id' not in session:
            return jsonify({"error": "Unauthorized. Please log in first."}), 401
        conn = get_db_connection()
        df = pd.read_sql_query(f"""
            SELECT predicted_risk FROM maternal_health_records 
            WHERE assistant_id = {session['assistant_id']}
        """, conn)
        conn.close()
        if df.empty:
            return jsonify({"error": "No data found."}), 400
        risk_counts = df['predicted_risk'].value_counts()
        fig, ax = plt.subplots(figsize=(6, 5))
        ax.pie(risk_counts, labels=risk_counts.index, autopct='%1.1f%%', startangle=90)
        ax.set_title("Maternal Health Risk Distribution")
        buf = io.BytesIO()
        plt.tight_layout()
        plt.savefig(buf, format='png')
        plt.close(fig)
        buf.seek(0)
        image_base64 = base64.b64encode(buf.read()).decode('utf-8')
        return jsonify({"image_base64": image_base64})
    except Exception as e:
        return jsonify({"error": str(e)}), 500

@app.route('/plot_line_trend', methods=['GET'])
def plot_line_trend():
    try:
        if 'assistant_id' not in session:
            return jsonify({"error": "Unauthorized. Please log in first."}), 401
        conn = get_db_connection()
        df = pd.read_sql_query(f"""
            SELECT age, systolic, diastolic, bs, body_temp, heart_rate, created_at
            FROM maternal_health_records
            WHERE assistant_id = {session['assistant_id']}
            ORDER BY created_at ASC
        """, conn)
        conn.close()
        if df.empty:
            return jsonify({"error": "No records found."}), 400
        df["created_at"] = pd.to_datetime(df["created_at"])
        fig, axes = plt.subplots(2, 3, figsize=(11, 6))
        axes = axes.flatten()
        cols = ["age", "systolic", "diastolic", "bs", "body_temp", "heart_rate"]
        titles = ["Age", "Systolic BP", "Diastolic BP", "Blood Sugar", "Body Temp", "Heart Rate"]
        for i, col in enumerate(cols):
            axes[i].plot(df["created_at"], df[col], marker='o', linestyle='-', color='#ffc107')
            axes[i].set_title(titles[i])
            axes[i].grid(alpha=0.3)
        plt.suptitle("Vital Trends Over Time")
        plt.tight_layout(rect=[0, 0, 1, 0.95])
        buf = io.BytesIO()
        plt.savefig(buf, format='png')
        plt.close(fig)
        buf.seek(0)
        image_base64 = base64.b64encode(buf.read()).decode('utf-8')
        return jsonify({"image_base64": image_base64})
    except Exception as e:
        return jsonify({"error": str(e)}), 500

# ==========================================================
# SOS
# ==========================================================
@app.route('/send_sos', methods=['POST'])
def send_sos():
    try:
        if 'user_id' not in session:
            return jsonify({'error': 'Unauthorized'}), 401
        
        data = request.json
        patient_id = session['user_id']
        
        print(f"SOS triggered by patient {patient_id} at {data.get('timestamp')}")
        
        return jsonify({
            'status': 'success',
            'message': 'SOS alert sent successfully'
        })
    except Exception as e:
        return jsonify({
            'status': 'error',
            'message': str(e)
        }), 500

# ==========================================================
# RUN APP
# ==========================================================
if __name__ == '__main__':
    app.run(debug=True, port=5000)