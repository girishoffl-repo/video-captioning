# AI-Based Video Captioning and Real-Time Analysis

A Python-based computer vision project that explores automatic video caption generation, real-time webcam captioning, facial emotion recognition, and basic focus estimation using deep learning models.

The project integrates **BLIP** for image caption generation, **DeepFace** for facial emotion analysis, **MediaPipe** for facial landmark detection, and **OpenCV** for video processing and webcam interaction.

## Features

### 1. Video Captioning

- Reads video files using OpenCV.
- Extracts frames at configurable time intervals.
- Processes selected frames using the BLIP image captioning model.
- Generates natural-language descriptions for individual frames.
- Combines the generated captions to produce an overall video description.

### 2. Real-Time Webcam Captioning

- Captures live video using a webcam.
- Generates image descriptions using BLIP.
- Performs caption generation in a background thread.
- Uses Python queues for frame processing and communication between threads.
- Displays generated captions alongside the live webcam feed.

### 3. Facial Emotion Recognition

- Analyzes facial expressions using DeepFace.
- Identifies dominant facial emotions.
- Supports real-time emotion analysis through webcam input.
- Displays emotion recognition results on the video feed.

### 4. Focus Estimation

- Detects facial landmarks using MediaPipe Face Mesh.
- Calculates Eye Aspect Ratio (EAR) to estimate eye closure.
- Uses facial position and expression-based conditions.
- Estimates basic attention status using predefined conditions.
- Displays focus estimation results in real time.

## Technologies Used

| Technology | Purpose |
|---|---|
| Python | Core programming language |
| OpenCV | Video processing and webcam access |
| PyTorch | Deep learning model execution |
| Hugging Face Transformers | Loading and running BLIP |
| BLIP | Image caption generation |
| DeepFace | Facial emotion recognition |
| MediaPipe | Facial landmark detection |
| Pillow | Image processing and conversion |
| Threading | Background model processing |
| Queue | Communication between processing threads |

## Project Structure

```text
AI-Project/
│
├── models/
│   └── blip-base/                  # Downloaded BLIP model files
│
└── video-captioning/
    │
    ├── venv/                       # Python virtual environment
    ├── 185787-876545918_small.mp4  # Sample input video
    ├── listening.py                # MediaPipe + DeepFace
    ├── live-captioning.py          # BLIP + DeepFace + threading
    ├── test.py                     # Dependency testing
    ├── video.py                    # Video captioning
    └── README.md
```

## Installation and Setup

### Prerequisites

- Python 3.x
- pip package manager
- Webcam for real-time analysis
- CPU or CUDA-compatible NVIDIA GPU
- Sufficient RAM and storage
- Pretrained BLIP model files

### 1. Clone the Repository

```bash
git clone <repository-url>
cd video-captioning
```

### 2. Create a Virtual Environment

```bash
python -m venv venv
```

### 3. Activate the Virtual Environment

For Windows PowerShell:

```powershell
.\venv\Scripts\Activate.ps1
```

### 4. Upgrade pip

```bash
python -m pip install --upgrade pip
```

### 5. Install Dependencies

```bash
pip install opencv-python pillow transformers torch deepface mediapipe
```

Depending on the installed DeepFace version, compatible TensorFlow and Keras dependencies may also be required.

## BLIP Model Setup

This project uses the pretrained **BLIP-base image captioning model** developed by Salesforce.

The model files are approximately 2 GB and are not included in the GitHub repository to avoid increasing repository size.

Download the model separately before running the video and webcam captioning scripts.

**Official Model Repository:**

[Salesforce BLIP Image Captioning Base](https://huggingface.co/Salesforce/blip-image-captioning-base)

### Model Download Instructions

1. Open the official Hugging Face model repository.
2. Download the required model weights and processor files.
3. Create a directory named `blip-base` inside the `models` directory.
4. Place the downloaded files inside that directory.
5. Ensure all required configuration, tokenizer, and model files are available.

Expected directory structure:

```text
AI-Project/
│
├── models/
│   └── blip-base/
│       ├── config.json
│       ├── model.safetensors
│       ├── preprocessor_config.json
│       ├── special_tokens_map.json
│       ├── tokenizer_config.json
│       └── vocab.txt
│
└── video-captioning/
    ├── video.py
    ├── live-captioning.py
    └── listening.py
```

### Loading the Model Locally

The model is loaded using Hugging Face Transformers:

```python
processor = BlipProcessor.from_pretrained("../models/blip-base")

model = BlipForConditionalGeneration.from_pretrained(
    "../models/blip-base"
)
```

**Note:** The relative model path assumes that the Python scripts are executed from the `video-captioning` directory and that the model is stored in the parent `models` directory.

## Running the Project

### 1. Video Captioning

Run:

```bash
python video.py
```

This script:

- Opens the configured MP4 video using OpenCV.
- Extracts frames at regular intervals.
- Converts frames into the required image format.
- Generates captions using the BLIP model.
- Displays individual frame captions in the terminal.
- Produces a final video description based on the most frequently generated caption.

### 2. Real-Time Webcam Captioning

Run:

```bash
python live-captioning.py
```

This script:

- Starts the webcam.
- Captures video frames continuously.
- Generates image captions using BLIP.
- Performs facial emotion analysis using DeepFace.
- Uses background threads and queues for processing.
- Displays captions, emotions, and basic focus estimation on the webcam feed.

Press `q` to exit.

### 3. Emotion and Focus Detection

Run:

```bash
python listening.py
```

This script:

- Starts webcam-based facial analysis.
- Detects facial landmarks using MediaPipe Face Mesh.
- Calculates Eye Aspect Ratio (EAR).
- Estimates eye closure.
- Recognizes facial emotions using DeepFace.
- Displays the estimated focus status.

Press `q` to exit.

### 4. Dependency Testing

Run:

```bash
python test.py
```

This script can be used to verify the required Python dependencies.

## How It Works

### Video Captioning Workflow

1. Open the input video using OpenCV.
2. Extract frames at configured intervals.
3. Convert extracted frames from BGR to RGB.
4. Pass the images through the BLIP processor.
5. Generate captions using the BLIP model.
6. Collect the generated captions.
7. Select the most frequently occurring caption as the final description.

### Real-Time Webcam Analysis Workflow

1. Capture frames continuously from the webcam.
2. Send selected frames to background processing queues.
3. Generate image captions using BLIP.
4. Analyze facial expressions using DeepFace.
5. Estimate focus using facial position and emotion-based conditions.
6. Display the results on the webcam feed.

### Focus Estimation Workflow

1. Capture webcam frames.
2. Detect facial landmarks using MediaPipe Face Mesh.
3. Calculate Eye Aspect Ratio (EAR) to estimate eye closure.
4. Analyze facial expressions using DeepFace.
5. Apply predefined decision conditions.
6. Display the estimated focus status.

## Hardware Acceleration

The project checks CUDA availability to determine whether an NVIDIA GPU can be used for model inference.

```python
device = "cuda" if torch.cuda.is_available() else "cpu"
```

- **GPU:** Uses CUDA for model processing when a compatible NVIDIA GPU and PyTorch installation are available.
- **CPU:** Falls back to CPU processing when CUDA is unavailable.

GPU acceleration requires a compatible NVIDIA GPU and an appropriately configured PyTorch installation.

## Limitations

- Video captions depend on the frames selected for processing.
- Activities occurring between extracted frames may be missed.
- BLIP generates image descriptions rather than understanding the complete temporal sequence of a video.
- Selecting the most frequently occurring caption may overlook changes in video activities.
- Facial emotion recognition does not reliably establish a person's actual emotional state.
- Facial position and expressions alone cannot accurately determine attention or concentration.
- Model inference performance depends on available CPU, GPU, and memory resources.

## Future Enhancements

- Generate detailed summaries of complete videos.
- Include timestamps for detected activities.
- Implement scene-change detection for improved frame selection.
- Optimize frame processing and model inference.
- Improve focus estimation using eye-gaze and head-pose analysis.
- Develop a graphical user interface for video uploads and real-time analysis.
- Improve memory management when processing large video files.

## Project Purpose

This project demonstrates the practical application of computer vision and deep learning techniques for image captioning, video analysis, facial emotion recognition, and real-time webcam processing.

It provides hands-on experience with:

- Pretrained vision-language models.
- Image and video processing.
- Facial landmark detection.
- Facial emotion analysis.
- Real-time webcam applications.
- Multithreading and queue-based processing.
- Deep learning model integration.

---

**Technologies:** Python | OpenCV | PyTorch | BLIP | Hugging Face Transformers | DeepFace | MediaPipe