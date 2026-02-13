import argparse
import sys
from pathlib import Path

# Add current dir to path to find core modules if run directly
sys.path.append(str(Path(__file__).parent))

from core.video_processing import chunk_video, concatenate_videos
from core.retrieval import CLIPRetriever
from core.vqa_model import VQAModel

def main():
    parser = argparse.ArgumentParser(description="Video Question Answering Pipeline (Chunk -> Filter -> Concatenate -> Answer)")
    parser.add_argument("--query", type=str, required=True, help="The question to ask")
    parser.add_argument("--video_path", type=str, required=True, help="Path to a single video or directory of videos")
    parser.add_argument("--output_dir", type=str, default="./results", help="Directory to save evaluation results and processed videos")
    parser.add_argument("--model_path", type=str, default="Qwen/Qwen2-VL-2B-Instruct", help="HuggingFace Model path for VQA")
    parser.add_argument("--use_retrieval", action="store_true", help="If video_path is a directory, use CLIP to find the best candidate first.")
    parser.add_argument("--device", type=str, default=None, help="Device to use (cuda/cpu)")

    args = parser.parse_args()
    
    # Ensure output dir exists
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # ---------------------------------------------------------
    # 1. Retrieval (Optional)
    # ---------------------------------------------------------
    video_path = Path(args.video_path)
    
    if video_path.is_dir():
        if args.use_retrieval:
            print(f"Running CLIP Retrieval in {video_path}...")
            # Look for common video formats
            extensions = ['*.mp4', '*.avi', '*.mkv', '*.mov']
            candidates = []
            for ext in extensions:
                candidates.extend(list(video_path.glob(ext)))
            candidates = sorted([str(p) for p in candidates])
            
            if not candidates:
                print("No videos found in directory.")
                return

            retriever = CLIPRetriever(device=args.device)
            results = retriever.search(args.query, candidates, top_k=1)
            
            if not results:
                print("Retrieval found no matches.")
                return
                
            best_match = results[0]
            video_path = Path(best_match['video_path'])
            print(f"Selected Best Candidate: {video_path.name} (Score: {best_match['score']:.4f})")
        else:
            print("Error: video_path is a directory but --use_retrieval is not set. Please point to a specific file or enable retrieval.")
            return

    if not video_path.exists():
        print(f"Error: Video path {video_path} does not exist.")
        return

    # ---------------------------------------------------------
    # 2. Chunking
    # ---------------------------------------------------------
    print(f"\n[Step 1] Chunking video: {video_path.name}")
    # Chunks are saved in a subdir of output_dir
    chunk_paths = chunk_video(video_path, chunk_duration=30, overlap=5, output_dir=out_dir)
    print(f"  > Generated {len(chunk_paths)} chunks.")

    # ---------------------------------------------------------
    # 3. Relevance Evaluation (Filtering)
    # ---------------------------------------------------------
    print(f"\n[Step 2] Initializing VQA Model ({args.model_path})...")
    vqa = VQAModel(model_name=args.model_path, device=args.device)
    
    print("\n[Step 3] Evaluating chunk relevance...")
    relevant_chunks = []
    
    for chunk in chunk_paths:
        # Check if chunk says "YES" to "Is this relevant?"
        is_relevant = vqa.check_relevance(chunk, args.query)
        if is_relevant:
            relevant_chunks.append(chunk)

    print(f"  > Found {len(relevant_chunks)} relevant chunks out of {len(chunk_paths)}.")
    
    if not relevant_chunks:
        print("No relevant content found to answer the question.")
        return

    # ---------------------------------------------------------
    # 4. Concatenation
    # ---------------------------------------------------------
    print(f"\n[Step 4] Concatenating relevant segments...")
    concat_video_path = out_dir / f"concat_{video_path.stem}_relevant.mp4"
    concatenate_videos(relevant_chunks, concat_video_path)
    print(f"  > Saved to: {concat_video_path}")

    # ---------------------------------------------------------
    # 5. Final Generation
    # ---------------------------------------------------------
    print(f"\n[Step 5] Generating Final Answer...")
    answer = vqa.answer_question(str(concat_video_path), args.query)
    
    print("\n" + "="*40)
    print(f" QUERY:  {args.query}")
    print(f" VIDEO:  {video_path.name}")
    print(f" ANSWER: {answer}")
    print("="*40 + "\n")

if __name__ == "__main__":
    main()
