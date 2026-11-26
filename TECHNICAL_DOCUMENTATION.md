# FotoSnoop Technical Documentation

## 1. Project Overview
**FotoSnoop** is a web-based Digital Forensics tool designed to detect image forgery and manipulation. It utilizes **Error Level Analysis (ELA)** combined with a **Convolutional Neural Network (CNN)** to analyze images for inconsistencies that suggest tampering (such as splicing, copy-move, or software retouching).

## 2. Technology Stack

### Frontend
*   **HTML5 & CSS3**: Provides the visual structure and styling.
*   **JavaScript (Vanilla)**: Handles user interactions, drag-and-drop file processing, and asynchronous API communication.

### Backend
*   **Python 3.10**: Primary server-side programming language.
*   **Flask (3.0.0)**: Lightweight WSGI web framework used to host the application and serve REST APIs.
*   **Gunicorn**: Production-grade HTTP server used to run the Flask application in deployment environments (like Docker/Hugging Face).

### Database
*   **SQLite**: Serverless, file-based relational database used to store upload history and analysis results.

### Machine Learning & Image Processing
*   **TensorFlow / Keras**: Deep learning framework used to load and run the pre-trained forgery detection model (`trained_model.h5`).
*   **Pillow (PIL)**: Python Imaging Library used for basic image manipulation and generating the ELA artifacts.
*   **ExifRead**: Library for extracting EXIF metadata (camera settings, timestamps, software info) from images.
*   **NumPy**: Fundamental package for scientific computing, used here for converting images into arrays for the ML model.

---

## 3. Architecture & Data Flow

 The application follows a simple **Client-Server architecture**:

1.  **Client (Browser)**: User uploads an image via the Drag & Drop interface.
2.  **API Layer (Flask)**: Receives the image, saves it temporarily, and triggers the analysis pipeline.
3.  **Processing Layer (Python)**:
    *   Generates ELA image.
    *   Extracts Metadata.
    *   Runs ML Inference.
4.  **Data Layer (SQLite)**: Stores the analysis result.
5.  **Response**: Returns the ELA image URL, Metadata, and Forgery Probability to the client.

---

## 4. Comprehensive Code Breakdown

### 4.1. Core Logic: Forgery Detection (`backend/forgery_detection.py`)
This file contains the "brains" of the operation.

#### A. Error Level Analysis (ELA) - `perform_ela()`
ELA works on the principle that JPEG is a lossy compression format. When an image is modified and resaved, the modified areas compress differently than the rest of the image.
1.  **Compression**: The original image is resaved at a known quality level (90%) to a temporary path.
2.  **Difference Calculation**: `ImageChops.difference(original, compressed)` calculates the pixel-by-pixel difference between the original and the re-compressed version.
3.  **Enhancement**: The difference values are usually very small (near black). `ImageEnhance.Brightness` amplifies these differences to make them visible to the human eye and the AI model. High-contrast areas in the ELA image typically indicate regions that have "different" compression artifacts, suggesting manipulation.

#### B. Metadata Extraction - `extract_metadata()`
Uses `exifread` to pull standard EXIF tags. This acts as a secondary check; e.g., if the "Software" tag mentions "Photoshop", it's a red flag.

#### C. ML Prediction - `predict_tampering()`
1.  **Model Loading**: Loads `trained_model.h5` (a pre-trained CNN).
2.  **Preprocessing**:
    *   Resizes the **ELA Image** (not the original) to **128x128** pixels.
    *   Flattens and reshapes the array to match the model's input shape `(1, 128, 128, 3)`.
    *   Normalizes pixel values by dividing by 255.0.
3.  **Inference**:
    *   The model outputs a score between 0 and 1.
    *   **Interpretation**: The model appears to be trained such that a low score indicates Forgery and a high score indicates Authenticity.
    *   **Calculation**: `Fake Probability = (1.0 - Model Output) * 100`.

### 4.2. API & Server (`backend/app.py`)
*   **Route `/api/upload` (POST)**:
    *   Validates file extension (png, jpg, jpeg).
    *   Saves the file securely using `werkzeug.secure_filename`.
    *   Calls `analyze_image` (the orchestrator function).
    *   Saves the result (filename, ELA path, JSON metadata, suspicious flag) to SQLite via `save_upload`.
    *   Returns a JSON object with URLs and scores to the frontend.
*   **Route `/`**: Serves the frontend `index.html`.
*   **Route `/uploads/<filename>`**: Serves the stored images (both original and generated ELA).

### 4.3. Database (`backend/database.py`)
*   **Schema**:
    *   `uploads` table: Stores `id`, `filename`, `upload_time`, `ela_path` (path to generated ELA image), `metadata` (JSON string), and `is_suspicious` (boolean).
*   **Functions**: `init_db()` ensures table exists on startup. `save_upload()` and `get_all_uploads()` handle data persistence.

### 4.4. Frontend Logic (`frontend/script.js`)
*   **Event Listeners**: Handles Drag & Drop events (`dragenter`, `drop`) to highlight the UI.
*   **`uploadFile` Function**:
    *   Uses `FormData` to package the file.
    *   Sends an asynchronous `fetch` request to `/api/upload`.
    *   On success, calls `showResults`.
*   **`showResults` Function**:
    *   Updates the `<img>` `src` attributes to show the original and ELA images.
    *   Parses the returned JSON metadata and renders it in a grid.
    *   Updates the "Verdict" banner based on the `is_suspicious` flag and `fake_score`.

## 5. Deployment (Docker)
The `Dockerfile` defines the production environment:
*   **Base Image**: `python:3.10`.
*   **Dependencies**: Installs `requirements.txt`.
*   **Permissions**: Sets permissions for the `uploads` folder and database to ensure the application can write data at runtime (critical for SQLite in containerized environments).
*   **Entrypoint**: Uses `gunicorn` to serve the app on port `7860` (standard for Hugging Face Spaces).
