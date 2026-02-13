import cv2
import os
from pathlib import Path
import subprocess

def chunk_video(video_path, chunk_duration=30, overlap=5, output_dir="./chunks"):
    """
    Splits a video into overlapping chunks.
    """
    video_path = Path(video_path)
    output_dir = Path(output_dir) / f"chunks_{video_path.stem}"
    output_dir.mkdir(exist_ok=True, parents=True)

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise ValueError(f"Unable to open video file {video_path}")

    fps = cap.get(cv2.CAP_PROP_FPS)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    duration = total_frames / fps
    cap.release()

    chunk_paths = []
    start_time = 0
    chunk_idx = 0

    # If video is shorter than chunk_duration, just return the video itself (copied or hardlinked)
    # But usually we strictly want chunks. 
    
    while start_time < duration:
        # If the remaining time is very small, we might skip it or include it.
        # Logic: end_time is clamped to duration.
        end_time = min(start_time + chunk_duration, duration)
        
        # Stop if the chunk would be too small? 
        if end_time - start_time < 1.0: 
            break

        chunk_path = (
            output_dir
            / f"{video_path.stem}_chunk_{chunk_idx:04d}_{chunk_duration}_{overlap}.mp4"
        )

        if not chunk_path.exists():
            # Extract the chunk using ffmpeg
            # -y overwrites without asking
            # -ss before -i is faster seeking, but less accurate. After -i is more accurate.
            # Using -ss after -i involves decoding, which is safer for exact cuts.
            cmd = (
                f'ffmpeg -y -hide_banner -loglevel error -i "{video_path}" '
                f'-ss {start_time} -to {end_time} '
                f'-c:v libx264 -preset fast -crf 23 -c:a aac "{chunk_path}"'
            )
            subprocess.run(cmd, shell=True, check=True)

        chunk_paths.append(str(chunk_path))
        
        start_time += chunk_duration - overlap
        chunk_idx += 1

    return chunk_paths


def concatenate_videos(video_paths, output_path):
    """
    Concatenates a list of video paths into a single video file.
    """
    if not video_paths:
        raise ValueError("No video paths provided for concatenation")

    output_path = Path(output_path)
    output_path.parent.mkdir(exist_ok=True, parents=True)
    concat_list_path = output_path.with_suffix(".txt")

    # Create proper absolute paths for ffmpeg concat file
    with open(concat_list_path, "w") as f:
        for video_path in video_paths:
            f.write(f"file '{Path(video_path).resolve()}'\n")

    # ffmpeg concat demuxer
    cmd = (
        f"ffmpeg -y -hide_banner -loglevel error -f concat -safe 0 -i {concat_list_path} "
        f"-c:v libx264 -preset fast -crf 23 -c:a aac {output_path}"
    )
    subprocess.run(cmd, shell=True, check=True)
    
    if concat_list_path.exists():
        os.remove(concat_list_path)
        
    return str(output_path)


def extract_frame(video_path, time_offset=None):
    """
    Extracts a frame from the video. 
    If time_offset is None, extracts the middle frame.
    Returns RGB numpy array or None.
    """
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        return None
    
    if time_offset is None:
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        if total_frames > 0:
            middle_frame = total_frames // 2
            cap.set(cv2.CAP_PROP_POS_FRAMES, middle_frame)
    else:
        fps = cap.get(cv2.CAP_PROP_FPS)
        frame_num = int(time_offset * fps)
        cap.set(cv2.CAP_PROP_POS_FRAMES, frame_num)

    ret, frame = cap.read()
    cap.release()
    
    if ret:
        return cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    return None
