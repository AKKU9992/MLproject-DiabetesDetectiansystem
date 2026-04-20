import os
import pickle
import numpy as np
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.prompts import PromptTemplate

# Model path definition
MODEL_PATH = "diabetes_model.pkl"

def load_model():
    """Loads the trained RandomForest model from pickle file."""
    if os.path.exists(MODEL_PATH):
        try:
            with open(MODEL_PATH, "rb") as f:
                model = pickle.load(f)
            return model
        except Exception as e:
            print(f"Error loading model: {e}")
            return None
    return None

def preprocess_input(gender_str, age, stress_level_str, smoking_str, height_cm, weight_kg):
    """
    Processes raw inputs from the user UI to the feature format required by the model.
    """
    # 1. Gender -> Numeric
    gender_map = {'Female': 0, 'Male': 1, 'Other': 2}
    gender = gender_map.get(gender_str, 0)
    
    # 2. Stress Level Proxy -> Hypertension (0 or 1)
    # High stress equates to a hypertension proxy of 1, Low stress to 0.
    hypertension = 1 if str(stress_level_str).lower() == 'high' else 0
    
    # 3. Smoking History -> Numeric
    smoking_map = {'No Info': 0, 'never': 1, 'former': 2, 'current': 3, 'not current': 4, 'ever': 5}
    smoking = smoking_map.get(smoking_str, 0)
    
    # 4. Height and Weight -> BMI
    if height_cm > 0:
        height_m = height_cm / 100.0
        bmi = weight_kg / (height_m ** 2)
    else:
        bmi = 0
        
    # The selected features during training: ['gender', 'age', 'hypertension', 'smoking_history', 'bmi']
    features = np.array([[gender, age, hypertension, smoking, bmi]])
    
    return features, bmi

def predict_diabetes(user_data):
    """
    Takes user_data dictionary, preprocesses it, and runs inference.
    Returns: prediction (0 or 1), probability of diabetes, calculated BMI
    """
    model = load_model()
    if model is None:
        raise Exception("Model 'diabetes_model.pkl' not found. Please run the Jupyter notebook first to train and save the model.")
        
    features, bmi = preprocess_input(
        user_data.get('gender'),
        user_data.get('age'),
        user_data.get('stress_level'),
        user_data.get('smoking_history'),
        user_data.get('height_cm'),
        user_data.get('weight_kg')
    )
    
    # Run prediction
    prediction = model.predict(features)[0]
    prob = model.predict_proba(features)[0][1] # Probability of Class '1' (Diabetes)
    
    return prediction, prob, bmi

def generate_health_advice(prediction, prob, user_data):
    """
    Uses LangChain and an LLM to generate an explanation and personalized health advice.
    """
    try:
        os.environ["GOOGLE_API_KEY"] = "AIzaSyBA_1R6Nmimo-qlwL4Cm_eP_8EYMiNyI6Q"
        
        # Initialize Google Gemini Chat Model via LangChain
        llm = ChatGoogleGenerativeAI(model="gemini-2.5-flash", temperature=0.7)
        
        # Prepare the prompt
        template = """
        You are a professional empathetic AI Health Assistant.
        
        Here is the user's health profile:
        - Age: {age}
        - Gender: {gender}
        - Stress/Hypertension level: {stress_level}
        - Smoking History: {smoking_history}
        - BMI: {bmi:.2f} (Calculated from Height: {height_cm}cm, Weight: {weight_kg}kg)
        
        Our machine learning Random Forest model evaluated this profile and predicted:
        Result: {result_status}
        Risk Probability of Diabetes: {prob}%
        
        Task:
        1. Explain the risk score based on the user's provided features in a clear, supportive, and professional tone.
        2. Provide actionable lifestyle and health advice tailored to their specific conditions (focusing on their BMI, smoking history, and stress level).
        3. End with a clear disclaimer stating that you are an AI assistant and this result is not a substitute for professional medical diagnosis. Tell them to consult a qualified healthcare provider.
        """
        
        prompt = PromptTemplate(
            input_variables=[
                "age", "gender", "stress_level", "smoking_history", 
                "bmi", "height_cm", "weight_kg", "result_status", "prob"
            ],
            template=template
        )
        
        chain = prompt | llm
        
        # Compute BMI again just for the prompt display or pass it directly
        _, bmi = preprocess_input(
            user_data['gender'], user_data['age'], user_data['stress_level'], 
            user_data['smoking_history'], user_data['height_cm'], user_data['weight_kg']
        )
        
        result_status = "High Risk (Positive)" if prediction == 1 else "Low Risk (Negative)"
        
        response = chain.invoke({
            "age": user_data['age'],
            "gender": user_data['gender'],
            "stress_level": user_data['stress_level'],
            "smoking_history": user_data['smoking_history'],
            "bmi": bmi,
            "height_cm": user_data['height_cm'],
            "weight_kg": user_data['weight_kg'],
            "result_status": result_status,
            "prob": round(prob * 100, 2)
        })
        
        return response.content
        
    except Exception as e:
        return f"Warning: Could not connect to the AI Assistant to generate advice. Error details: {e}"
