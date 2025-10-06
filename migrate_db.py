# Replace your existing /gestation route with this:

from flask import Flask, render_template, request, redirect, url_for, flash, session
import numpy as np
import matplotlib.pyplot as plt
import io
import base64

# Ensure your Flask app is initialized somewhere in your project
app = Flask(__name__)

# Ensure model1 and get_db_connection are defined/imported elsewhere in your project

@app.route('/gestation', methods=['GET', 'POST'])
def gestation_page():
    # Check if user is logged in
    if 'user_id' not in session:
        flash("Please log in first.", "error")
        return redirect(url_for('login_page'))
    
    result = None
    plot_url = None

    if request.method == 'POST':
        try:
            if model1 is None:
                result = "Error: Model not loaded properly"
                return render_template('gestation.html', result=result, plot_url=plot_url)

            # Collect input values
            age = float(request.form['Age'])
            bmi = float(request.form['BMI'])
            blood_sugar = float(request.form['Blood_Sugar'])
            pre_existing = int(request.form['Pre_Existing_Conditions'])
            gravidity = int(request.form['Gravidity'])
            parity = int(request.form['Parity'])

            # Prepare features
            features = np.array([[age, bmi, blood_sugar, pre_existing, gravidity, parity]])

            # Predict
            if hasattr(model1, 'predict'):
                prediction = model1.predict(features)[0]
            else:
                result = "Error: Model doesn't support prediction"
                return render_template('gestation.html', result=result, plot_url=plot_url)
            
            result = "High Risk" if prediction == 1 else "Low Risk"
            
            # Save prediction to database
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

            # Create visualization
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
            
            # Add value labels on bars
            for bar, value in zip(bars, values):
                height = bar.get_height()
                plt.text(bar.get_x() + bar.get_width()/2., height,
                        f'{value:.1f}',
                        ha='center', va='bottom', fontweight='bold')
            
            plt.tight_layout()

            # Convert plot to base64
            buf = io.BytesIO()
            plt.savefig(buf, format='png', dpi=100, bbox_inches='tight', facecolor='white')
            buf.seek(0)
            plot_data = base64.b64encode(buf.getvalue()).decode('utf-8')
            plot_url = f"data:image/png;base64,{plot_data}"
            plt.close()

        except Exception as e:
            result = f"Error: {str(e)}"

    return render_template('gestation.html', result=result, plot_url=plot_url)