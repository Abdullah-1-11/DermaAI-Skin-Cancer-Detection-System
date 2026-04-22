# import required libraries
from fastapi import FastAPI,File,UploadFile
from predict_api import Prediction
from PIL import Image
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse
import io
import csv
import time

# Initialize prediction class
pred=Prediction()

# Create FastAPI app
app=FastAPI()

# Temporary storage for last prediction (used for CSV download)
prediction_csv={}

# Enable CORS (allow frontend to connect with backend)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# ===========================
# Prediction API Endpoint
# ===========================
@app.post("/predict")
async def prediction(file:UploadFile=File(...)):
    global prediction_csv

    # Read uploaded image file
    image_bytes=await file.read()

    # Convert bytes → PIL image
    image=Image.open(io.BytesIO(image_bytes)).convert("RGB")

    # Get model prediction
    model_prediction=pred.predict(image)

    # Store result for CSV download
    prediction_csv={
        "file_name":file.filename,
        "prediction":model_prediction["label"],
        "confidence":model_prediction["confidence"],
        "Time":time.ctime()
    }

    # Return API response to frontend
    return {
        "Prediction":model_prediction["label"],
        "Confidence":(model_prediction["confidence"]),
        "GradCAM": model_prediction["gradcam"]
    }

# ===========================
# CSV Download Endpoint
# ===========================
@app.get("/csv_download")
def download():
    # Create CSV in memory (no file saving)
    output=io.StringIO()
    writer=csv.writer(output)

    # Write header
    writer.writerow(["File Name","Prediction","Confidence %","Time"])

    # Write last prediction
    writer.writerow([prediction_csv["file_name"],prediction_csv["prediction"],prediction_csv["confidence"],prediction_csv["Time"]])

    # Reset pointer to start
    output.seek(0)

    # Send CSV as downloadable response
    return StreamingResponse(output,media_type="text/csv",headers={
        "Content-Disposition": "attachment; filename=prediction.csv"
    })
