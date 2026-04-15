from fastapi import FastAPI, UploadFile, File, HTTPException, BackgroundTasks
from fastapi.responses import JSONResponse
from fastapi.staticfiles import StaticFiles
from fastapi.middleware.cors import CORSMiddleware
import shutil
import os
from pathlib import Path
import time
from demo import demo

# Initialize the FastAPI app
app = FastAPI(title="Music Emotion Recognition API")

# Enable CORS (for development)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Set up paths
PROJECT_ROOT = Path(__file__).parent
OUTPUT_DIR = PROJECT_ROOT / "demo_output"
FRONTEND_DIR = PROJECT_ROOT / "frontend"
UPLOADS_DIR = PROJECT_ROOT / "uploads"

# Ensure directories exist
OUTPUT_DIR.mkdir(exist_ok=True)
FRONTEND_DIR.mkdir(exist_ok=True)
UPLOADS_DIR.mkdir(exist_ok=True)

# Mount static directories
app.mount("/demo_output", StaticFiles(directory=str(OUTPUT_DIR)), name="outputs")
# We will mount frontend at the bottom so it doesn't shadow /api/...
# app.mount("/", StaticFiles(directory=str(FRONTEND_DIR), html=True), name="frontend")

def clean_old_files():
    """Basic cleanup to prevent infinite disk usage by deleting files older than 1 hour"""
    current_time = time.time()
    for directory in [OUTPUT_DIR, UPLOADS_DIR]:
        for filepath in directory.glob("*.*"):
            if filepath.is_file() and (current_time - filepath.stat().st_mtime > 3600):
                try:
                    os.remove(filepath)
                except Exception as e:
                    pass

@app.post("/api/analyze")
async def analyze_audio(background_tasks: BackgroundTasks, file: UploadFile = File(...)):
    """Endpoint to receive an audio file, run the emotion model, and return the data."""
    if not file.filename:
        raise HTTPException(status_code=400, detail="No file uploaded")
    
    # Save uploaded file
    file_extension = Path(file.filename).suffix
    if not file_extension:
        file_extension = ".mp3"
        
    safe_filename = f"upload_{int(time.time())}{file_extension}"
    upload_path = UPLOADS_DIR / safe_filename
    
    try:
        with open(upload_path, "wb") as buffer:
            shutil.copyfileobj(file.file, buffer)
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Failed to save file: {str(e)}")
        
    try:
        # Run demo pipeline
        # demo() returns standard dict with segment array, averges, filename, etc.
        results = demo(str(upload_path), str(OUTPUT_DIR))
        
        # Schedule cleanup task
        background_tasks.add_task(clean_old_files)
        
        # Build URLs for the client
        base_name = results["base_name"]
        
        return JSONResponse({
            "success": True,
            "overall": {
                "avg_arousal": results["avg_arousal"],
                "avg_valence": results["avg_valence"],
                "emotion": results["overall_emotion"]
            },
            "calibrations": {
                "amplified": results["amplified_strength"],
                "inverted": results["inverted_strength"]
            },
            "segments": results["segments"],
            "urls": {
                "original_audio": "/demo_output/01_original.wav",
                "amplified_audio": "/demo_output/02_emotion_amplified.wav",
                "inverted_audio": "/demo_output/03_emotion_inverted.wav",
                "timeseries_plot": f"/demo_output/emotion_timeseries_{base_name}.png",
                "scatter_plot": f"/demo_output/arousal_valence_scatter_{base_name}.png",
                "csv_data": f"/demo_output/emotion_segment_analysis_{base_name}.csv"
            }
        })
    except Exception as e:
        # cleanup failed upload
        if upload_path.exists():
            os.remove(upload_path)
        import traceback
        traceback.print_exc()
        raise HTTPException(status_code=500, detail=f"Analysis failed: {str(e)}")

# Mount frontend catch-all
app.mount("/", StaticFiles(directory=str(FRONTEND_DIR), html=True), name="frontend")

if __name__ == "__main__":
    import uvicorn
    # Make sure to run inside the correct venv or have requirements installed.
    uvicorn.run(app, host="0.0.0.0", port=8000)
