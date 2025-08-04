from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, constr
import joblib

app = FastAPI()

# Making it possible to choose a model to use it for API
available_models = ['knn', 'random_forest', 'logistic_regression']
model_name = available_models[1]  # random_forest

# loading the model
try:
    vectorizer = joblib.load(f"models/vectorizer.pkl")
    model = joblib.load(f"models/{model_name}.pkl")
except Exception as e:
    print(f"Error loading model or vectorizer: {e}")
    vectorizer = None
    model = None

class ClassificationRequest(BaseModel):
    purpose_text: constr(min_length=1, strip_whitespace=True)

class ClassificationResponse(BaseModel):
    predicted_type: str

# first endpoint
@app.post("/classify", response_model=ClassificationResponse)
async def classify(request: ClassificationRequest):
    if not model or not vectorizer:
        raise HTTPException(status_code=500, detail="Model not loaded")

    try:
        clean_text = request.purpose_text.lower().strip()
        vector = vectorizer.transform([clean_text])
        prediction = model.predict(vector)[0]
        return ClassificationResponse(predicted_type=prediction)
    except Exception as e:
        raise HTTPException(status_code=500, detail='Prediction failed')

# second endpoint
@app.get("/status")
def status():
    return {
        "model": model_name,
        "loaded": model is not None,
        "classes": list(getattr(model, "classes_", []))
    }