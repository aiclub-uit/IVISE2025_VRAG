import torch
from transformers import Qwen2VLForConditionalGeneration, AutoTokenizer, AutoProcessor
from qwen_vl_utils import process_vision_info
import numpy as np
import cv2

class VQAModel:
    def __init__(self, model_name="Qwen/Qwen2-VL-2B-Instruct", device=None):
        self.device = device if device else ("cuda" if torch.cuda.is_available() else "cpu")
        self.model_name = model_name
        
        print(f"[VQA] Loading model: {model_name} on {self.device}...")
        try:
            # Using Qwen2-VL as the default example as it supports video natively
            self.model = Qwen2VLForConditionalGeneration.from_pretrained(
                model_name,
                torch_dtype=torch.float16 if self.device == "cuda" else "auto",
                device_map="auto" if self.device == "cuda" else None
            )
            self.processor = AutoProcessor.from_pretrained(model_name)
        except Exception as e:
            print(f"Error loading model: {e}")
            raise

    def check_relevance(self, video_path, query):
        """
        Asks the model if the video chunk is relevant to the query.
        Returns True/False.
        """
        prompt = (
            f"Based on the video content, you must answer if the following question can be answered from the visual information: "
            f"\"{query}\". Answer strictly with 'YES' or 'NO'."
        )
        
        response = self.chat(video_path, prompt)
        print(f"  > Relevance for {video_path.split('/')[-1]}: {response}")
        
        # Heuristic to determine yes/no
        resp_lower = response.lower()
        if "yes" in resp_lower:
            return True
        return False

    def answer_question(self, video_path, query):
        """
        Generates a final answer for the question given the video.
        """
        prompt = f"Based on the video content, answer the following question: \"{query}\""
        response = self.chat(video_path, prompt)
        return response

    def chat(self, video_path, prompt, sample_fps=1):
        """
        Runs inference on the video.
        """
        # Prepare messages
        messages = [
            {
                "role": "user",
                "content": [
                    {
                        "type": "video",
                        "video": str(video_path),
                        # Optional: limit frames or fps if needed
                        # "max_pixels": 360 * 420, 
                        # "fps": 1.0, 
                    },
                    {"type": "text", "text": prompt},
                ],
            }
        ]

        # Preprocess
        text = self.processor.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )
        image_inputs, video_inputs = process_vision_info(messages)
        
        inputs = self.processor(
            text=[text],
            images=image_inputs,
            videos=video_inputs,
            padding=True,
            return_tensors="pt",
        )
        inputs = inputs.to(self.model.device)

        # Inference
        with torch.no_grad():
            generated_ids = self.model.generate(**inputs, max_new_tokens=128)
            generated_ids_trimmed = [
                out_ids[len(in_ids) :] for in_ids, out_ids in zip(inputs.input_ids, generated_ids)
            ]
            output_text = self.processor.batch_decode(
                generated_ids_trimmed, skip_special_tokens=True, clean_up_tokenization_spaces=False
            )
        
        return output_text[0]
