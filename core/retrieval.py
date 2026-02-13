import torch
from PIL import Image
try:
    from transformers import CLIPProcessor, CLIPModel
except ImportError:
    print("Transformers library not found. Please install text-clip dependencies.")
    CLIPProcessor = None
    CLIPModel = None

from .video_processing import extract_frame

class CLIPRetriever:
    def __init__(self, model_name="openai/clip-vit-base-patch32", device=None):
        if CLIPModel is None:
            raise ImportError("Transformers not installed.")
            
        self.device = device if device else ("cuda" if torch.cuda.is_available() else "cpu")
        print(f"[Retrieval] Loading CLIP model: {model_name} on {self.device}...")
        self.model = CLIPModel.from_pretrained(model_name).to(self.device)
        self.processor = CLIPProcessor.from_pretrained(model_name)

    def search(self, query, video_paths, top_k=1):
        """
        Ranks videos by extracting a representative frame and matching with query.
        """
        frames = []
        valid_indices = []
        
        print(f"[Retrieval] Processing {len(video_paths)} videos...")
        for idx, vp in enumerate(video_paths):
            # For simplicity, we extract the middle frame.
            # In a production pipeline, we might extract multiple frames and average scores.
            frame = extract_frame(vp)
            if frame is not None:
                frames.append(Image.fromarray(frame))
                valid_indices.append(idx)
        
        if not frames:
            return []

        # Process inputs
        inputs = self.processor(text=[query], images=frames, return_tensors="pt", padding=True)
        inputs = {k: v.to(self.device) for k, v in inputs.items()}

        with torch.no_grad():
            outputs = self.model(**inputs)
            # logits_per_image: [num_images, num_text] -> [N, 1]
            logits_per_image = outputs.logits_per_image
            
        scores = logits_per_image.squeeze(1).cpu().numpy()
        
        # Sort by score descending
        sorted_indices = scores.argsort()[::-1]
        
        results = []
        for i in range(min(top_k, len(sorted_indices))):
            original_idx = valid_indices[sorted_indices[i]]
            results.append({
                "video_path": video_paths[original_idx],
                "score": float(scores[sorted_indices[i]])
            })
            
        return results
