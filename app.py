from fastapi import FastAPI, HTTPException
import joblib
import pandas as pd

# 1️⃣ Crée l'application
app = FastAPI()

# 2️⃣ Charge le modèle UNE SEULE FOIS au démarrage
model = joblib.load("model.joblib")

# 3️⃣ Route racine (juste pour tester que l'API fonctionne)
@app.get("/")
def root():
    return {"message": "Gender Prediction API is running"}

# 4️⃣ Route de prédiction
@app.get("/predict")
def predict(name: str):

    # Sécurité : vérifier que le nom n'est pas vide
    if not name:
        raise HTTPException(status_code=400, detail="Name cannot be empty")

    # Nettoyage minimal
    name = name.lower()

    # Feature engineering (IMPORTANT)
    last_letter = name[-1]

    # Transformer en DataFrame (comme pendant le training)
    input_df = pd.DataFrame({"last_letter": [last_letter]})

    # Prédiction
    prediction = model.predict(input_df)[0]

    # Convertir en M / F
    gender = "F" if prediction == 1 else "M"

    return {
        "name": name,
        "gender": gender
    }