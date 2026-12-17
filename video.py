import cv2
import torch
from PIL import Image
from transformers import BlipProcessor, BlipForConditionalGeneration
import os

# Load BLIP model (CPU mode)
device = "cuda" if torch.cuda.is_available() else "cpu"
print(f"Running on: {device}")

processor = BlipProcessor.from_pretrained("../models/blip-base")
model = BlipForConditionalGeneration.from_pretrained("../models/blip-base")

# Extract frames from video at intervals
def extract_frames(video_path, interval=30):
    cap = cv2.VideoCapture(video_path)
    frames = []
    frame_num = 0
    
    if not cap.isOpened():
        print(f"Error opening video file: {video_path}")
        return []

    while True:
        ret, frame = cap.read()
        if not ret:
            break
        if frame_num % interval == 0:
            frames.append(frame)
        frame_num += 1

    cap.release()
    print(f"Extracted {len(frames)} frames from video.")
    return frames

# Generate caption for a single image
def caption_frame(frame):
    image = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
    inputs = processor(images=image, return_tensors="pt").to(device)
    out = model.generate(**inputs)
    caption = processor.decode(out[0], skip_special_tokens=True)
    return caption

# Generate final description from multiple frames
def generate_video_caption(video_path, interval=30):
    frames = extract_frames(video_path, interval)
    if not frames:
        return "No frames extracted. Check video path."

    captions = []
    for i, frame in enumerate(frames):
        print(f"Captioning frame {i+1}/{len(frames)}...")
        caption = caption_frame(frame)
        print(" →", caption)
        captions.append(caption)

    # Use most common caption (or just first one if small sample)
    final_caption = max(set(captions), key=captions.count)
    return final_caption

# ========= MAIN ========= #
if __name__ == "__main__":
    video_file = "D:/AI-Project/video-captioning/185787-876545918_small.mp4"  # Change to your input video path
    if not os.path.exists(video_file):
        print(f"Video file not found: {video_file}")
        exit(1)

    print("Processing video...")
    result = generate_video_caption(video_file, interval=60)  # every ~2s if 30fps
    print("\n🎯 Final Video Caption:", result)
