from flask import Flask, request, render_template
import numpy as np
import pandas as pd
import pickle
import logging

app = Flask(__name__)

# Configure logging
logging.basicConfig(level=logging.DEBUG, format='%(asctime)s - %(levelname)s - %(message)s')

# Load datasets
try:
    sym_des = pd.read_csv(r'E:\Project\med_ai\Di\dataset\symtoms_df.csv')
    precautions = pd.read_csv(r'E:\Project\med_ai\Di\dataset\precautions_df.csv')
    workout = pd.read_csv(r'E:\Project\med_ai\Di\dataset\workout_df.csv')
    description = pd.read_csv(r'E:\Project\med_ai\Di\dataset\description.csv')
    medications = pd.read_csv(r'E:\Project\med_ai\Di\dataset\medications.csv')
    diets = pd.read_csv(r'E:\Project\med_ai\Di\dataset\diets.csv')
    logging.info("Datasets loaded successfully.")
except Exception as e:
    logging.error(f"Error loading datasets: {e}")
    raise

# Load model and feature names
try:
    with open(r'E:\Project\med_ai\Di\models\svc.pkl', 'rb') as f:
        svc = pickle.load(f)
    with open(r'E:\Project\med_ai\Di\svc.pkl', 'rb') as f:
        feature_names = pickle.load(f)
    logging.info("Model and feature names loaded successfully.")
except Exception as e:
    logging.error(f"Error loading model or features: {e}")
    raise

# Disease label mapping
diseases_list = {
    0: 'Common Cold',
    1: 'Flu',
    2: 'Migraine',
    # Add more mappings as needed
}

# Helper function
def helper(dis):
    try:
        desc = " ".join(description[description['Disease'] == dis]['Description'].dropna())
        pre = precautions[precautions['Disease'] == dis][['Precaution_1', 'Precaution_2', 'Precaution_3', 'Precaution_4']].values.flatten().tolist()
        med = medications[medications['Disease'] == dis]['Medication'].dropna().tolist()
        die = diets[diets['Disease'] == dis]['Diet'].dropna().tolist()
        wrkout = workout[workout['disease'].str.lower() == dis.lower()]['workout'].dropna().tolist()

        return desc, pre, med, die, wrkout
    except Exception as e:
        logging.error(f"Error in helper function for disease {dis}: {e}")
        return None, None, None, None, None

# Prediction function
def get_predicted_value(patient_symptoms):
    try:
        input_vector = np.zeros(len(feature_names))
        for i, symptom in enumerate(feature_names):
            if symptom.lower() in patient_symptoms:
                input_vector[i] = 1
        prediction = svc.predict([input_vector])[0]
        return diseases_list.get(prediction, "Unknown")
    except Exception as e:
        logging.error(f"Error in prediction: {e}")
        return "Unknown"

# Routes
@app.route("/")
def index():
    return render_template("index.html")

@app.route('/predict', methods=['GET', 'POST'])
def predict():
    if request.method == 'POST':
        symptoms = request.form.get('symptoms', '').strip()
        if not symptoms or symptoms.lower() == "symptoms":
            message = "Please provide valid symptoms. Ensure they are comma-separated."
            logging.debug("Invalid symptom input.")
            return render_template('index.html', message=message)
        try:
            user_symptoms = [s.strip().lower() for s in symptoms.split(',')]
            logging.debug(f"Received symptoms: {user_symptoms}")
            predicted_disease = get_predicted_value(user_symptoms)
            dis_des, precautions_list, meds, diet, wrk = helper(predicted_disease)

            if not dis_des:
                return render_template('index.html', message="Error retrieving data for the predicted disease.")

            return render_template('index.html',
                                   predicted_disease=predicted_disease,
                                   dis_des=dis_des,
                                   my_precautions=precautions_list,
                                   medications=meds,
                                   my_diet=diet,
                                   workout=wrk)
        except Exception as e:
            logging.error(f"Error processing prediction: {e}")
            return render_template('index.html', message="An error occurred during prediction.")
    return render_template('index.html')

@app.route('/about')
def about():
    return render_template("about.html")

@app.route('/contact')
def contact():
    return render_template("contact.html")

@app.route('/developer')
def developer():
    return render_template("developer.html")

@app.route('/blog')
def blog():
    return render_template("blog.html")

if __name__ == '__main__':
    app.run(debug=True)