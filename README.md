# Video Question Answering Pipeline

This repository contains a demonstration pipeline for Video Question Answering (VQA) using a "Chunk -> Filter -> Concatenate -> Answer" approach.

## Pipeline Overview

1.  **Retrieval (Optional)**: If a directory of videos is provided, CLIP is used to select the most relevant video for the query.
2.  **Chunking**: The video is split into overlapping chunks (e.g., 30s segments).
3.  **Filtering**: A VQA model (e.g., Qwen2-VL) evaluates each chunk to determine if it contains relevant information ("Yes/No").
4.  **Concatenation**: Relevant chunks are merged into a single condensed video.
5.  **Generation**: The VQA model answers the original question based on the condensed video.

## Installation

Ensure you have `ffmpeg` installed on your system.

```bash
pip install -r requirements.txt
```

## Usage

### Run on a single video

```bash
python pipeline.py --query "What color is the car?" --video_path /path/to/video.mp4
```

### Run on a folder (with retrieval)

```bash
python pipeline.py --query "Find the scene with the red car" --video_path /path/to/video_folder --use_retrieval
```

## Models Used

-   **Retrieval**: `openai/clip-vit-base-patch32` (via Transformers)
-   **VQA**: `Qwen/Qwen2-VL-2B-Instruct` (via Transformers & Qwen-VL-Utils)

You can change the VQA model using the `--model_path` argument.
