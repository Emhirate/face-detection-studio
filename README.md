# 👁️ Face Detection Studio

**A modular, interactive computer vision application built with Python, OpenCV, and Streamlit.**

Face Detection Studio detects human faces in uploaded images and live browser-camera frames using the **Viola–Jones approach with OpenCV Haar Cascade classifiers**. It provides an interactive interface for adjusting detection parameters, visualizing detected faces, and downloading annotated images.

**Live Application:** [Face Detection Studio](https://face-detection-studio.streamlit.app/)

---

## 📸 Project Overview

Face Detection Studio brings a classical computer vision technique into a practical, user-friendly application.

Users can upload an image or use their browser camera to detect faces. Detected faces are highlighted with configurable bounding boxes, and processed images can be downloaded for later use.

The project was developed with an emphasis on modular architecture, input validation, maintainability, logging, automated testing, and cloud deployment.

## ✨ Features

- **Image Upload:** Upload images in JPG, JPEG, PNG, and BMP formats.
- **Live Camera Detection:** Use your browser camera for real-time face detection.
- **Adjustable Detection Settings:** Configure scale factor and minimum neighbors.
- **Custom Bounding Boxes:** Choose bounding-box colors and adjust thickness.
- **Visual Comparison:** View the original image alongside the detection result.
- **Face Count:** Display the number of detected faces.
- **Download Results:** Export annotated images in PNG format.
- **Input Validation:** Validate image dimensions, channels, and data types.
- **Logging:** Record processing events and capture errors for debugging.
- **Automated Testing:** Test important preprocessing and pipeline behaviors.
- **Cloud Deployment:** Deploy and access the application online through Streamlit Community Cloud.

## 🖥️ Application Preview

The application provides two main detection workflows:

### 1. Image Upload

Upload an image and view the original alongside the annotated result. Detected faces are highlighted with bounding boxes.

<img src="outputs/image-upload.png" alt="Face Detection Studio Image Upload" width="700">

### 2. Live Camera

Access your browser camera through the Streamlit interface and start or stop the video stream.

<img src="outputs/live-camera.png" alt="Face Detection Studio Live Camera" width="700">

## 🛠️ Technologies Used

| Technology       | Purpose                             |
| ---------------- | ----------------------------------- |
| Python           | Core programming language           |
| OpenCV           | Image processing and face detection |
| Haar Cascade     | Frontal-face detection classifier   |
| NumPy            | Image array operations              |
| Streamlit        | Interactive web interface           |
| streamlit-webrtc | Browser-camera streaming            |
| Pytest           | Automated testing                   |
| PyAV             | Video frame processing              |
| Pillow           | Image handling                      |

## 🧠 How It Works

The application uses a modular processing pipeline:

1. **Input:** Accept an uploaded image or browser-camera frame.
2. **Validation:** Check that the image has a supported structure and data type.
3. **Preprocessing:** Convert valid color images into grayscale.
4. **Detection:** Apply OpenCV's Haar Cascade frontal-face classifier.
5. **Annotation:** Draw configurable bounding boxes around detected faces.
6. **Output:** Display the result and, for uploaded images, provide a downloadable PNG.

### Detection Parameters

| Parameter              | Description                                                    |
| ---------------------- | -------------------------------------------------------------- |
| Scale Factor           | Controls the reduction between image scales during detection.  |
| Minimum Neighbors      | Controls how conservatively candidate detections are accepted. |
| Bounding-box Color     | Allows users to select the annotation color.                   |
| Bounding-box Thickness | Controls the thickness of detection rectangles.                |

The application uses a default scale factor of `1.1` and minimum neighbors of `3`.

## 🏗️ Project Architecture

The project separates the user interface from the core detection logic to improve reusability and maintainability.

```text
face-detection-studio/
│
├── app.py
│
├── src/
│   ├── __init__.py
│   ├── config.py
│   ├── detector.py
│   ├── preprocessing.py
│   ├── visualization.py
│   ├── pipeline.py
│   └── utils.py
│
├── tests/
│   └── test_pipeline.py
│
├── assets/
│   └── sample_images/
│
├── outputs/
│   ├── .gitkeep
│   ├── image-upload.png
│   └── live-camera.png
│
├── notebooks/
│   └── face_detection_lecture_notes.ipynb
│
├── requirements.txt
├── README.md
├── LICENSE
└── .gitignore
```

### Main Components

- **`app.py`** – Streamlit application interface and browser-camera integration.
- **`src/config.py`** – Central application settings and default values.
- **`src/preprocessing.py`** – Image validation and grayscale conversion.
- **`src/detector.py`** – Haar Cascade face detection.
- **`src/visualization.py`** – Bounding-box annotation.
- **`src/pipeline.py`** – Coordinates preprocessing, detection, and annotation.
- **`src/utils.py`** – Image decoding and utility functions.
- **`tests/test_pipeline.py`** – Automated tests for core pipeline behavior.

## ⚙️ Installation and Setup

### Prerequisites

- Python installed on your computer.
- Git.
- pip package manager.

### 1. Clone the Repository

```bash
git clone https://github.com/Emhirate/face-detection-studio.git
```

### 2. Navigate into the Project Directory

```bash
cd face-detection-studio
```

### 3. Create a Virtual Environment

```bash
python -m venv .venv
```

Activate it:

**Windows PowerShell**

```powershell
.venv\Scripts\Activate.ps1
```

**Windows Command Prompt**

```cmd
.venv\Scripts\activate
```

### 4. Install Dependencies

```bash
python -m pip install --upgrade pip
pip install -r requirements.txt
```

## ▶️ Running the Application Locally

From the project root directory, run:

```bash
streamlit run app.py
```

From your browser, run:
```bash
https://face-detection-studio.streamlit.app/
```

Streamlit will provide a local application address in your terminal. Open that address in your browser.

For live camera access, allow the browser's camera permission when prompted.


## 🧪 Running the Tests

The project includes automated tests for important image-processing and pipeline behaviors.

Run:

```bash
python -m pytest -q
```

**Latest recorded test result:**

```text
8 passed
```

The tests cover areas including:

- Grayscale image handling.
- Image validation.
- Invalid image data types.
- Four-channel image support.
- Pipeline behavior.
- Detection configuration.
- Color conversion.

## 🔧 Engineering Improvements

Several improvements were introduced beyond the initial implementation:

- Centralized configuration management.
- Input validation for safer image processing.
- Structured application logging.
- Improved default detection settings following sample-image testing.
- A consecutive-frame consistency check to reduce transient false detections in webcam mode.
- Automated tests for core functionality.
- Improved code organization and type annotations.
- A redesigned Streamlit interface while preserving existing detection functionality.
- Cloud deployment preparation through dependency management and GitHub integration.

## ⚠️ Limitations

- Haar Cascade detection can be affected by lighting, face orientation, occlusion, and image quality.
- The current detector focuses on frontal faces.
- The webcam consistency check is a simple temporal heuristic, not a full object-tracking system.
- Detection performance and accuracy may vary across different images and environments.
- Live camera functionality depends on browser permissions and WebRTC connectivity.

## 🚀 Future Improvements

Potential future development includes:

- Evaluate detection performance across more diverse datasets.
- Explore modern deep-learning-based face detectors.
- Improve detection robustness under challenging lighting and viewing angles.
- Add performance benchmarking.
- Improve webcam feedback and tracking behavior.
- Expand automated test coverage.

## 🔒 Face Detection vs. Face Recognition

This application performs **face detection, not face recognition**.

It identifies the locations of faces within an image or video frame. It does not identify individuals, match identities, or build biometric identity profiles.

## 🎯 Project Goal

The goal of Face Detection Studio was to transform a computer vision technique into a structured, interactive application while demonstrating practical skills in Python development, OpenCV, modular software design, interface development, debugging, automated testing, and application deployment.

## 👨‍💻 Author

**Azeez Idris Dolapo**

- GitHub: [Emhirate](https://www.github.com/Emhirate/)
- LinkedIn: [Azeez Idris](https://www.linkedin.com/in/idris-azeez/)
- Email: [idazeez350@gmail.com](mailto\:idazeez350@gmail.com)

## 📄 License

This project is distributed under the license included in the repository. See the `LICENSE` file for details.
