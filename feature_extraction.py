#!/usr/bin/env python3
"""
Modified Kaggle script to extract SPATIAL features from AI images
Enhanced with detailed progress tracking
"""

import os
import sys

print("📦 Installing dependencies...")
os.system("pip install -q qwen-vl-utils==0.0.8")
print("✅ Dependencies installed")

import torch
import numpy as np
from transformers import Qwen2_5_VLForConditionalGeneration, AutoProcessor
from qwen_vl_utils import process_vision_info
from PIL import Image
import time
from pathlib import Path
from tqdm import tqdm

# ==================== CONFIGURATION ====================

MODEL_PATH = "/kaggle/input/qwen25/qwen2.5-vl-3b"
IMAGES_DIR = "/kaggle/input/fake-inital-data/fake data"  # ← Your AI images folder
OUTPUT_DIR = "/kaggle/working/spatial_features_fake"
TARGET_SIZE = (256, 256)

# ==================== FEATURE EXTRACTION ====================

class SpatialFeatureExtractor:
    def __init__(self, model_path):
        """Initialize the Qwen2.5-VL model"""
        print("="*60)
        print("🚀 Qwen2.5-VL SPATIAL Feature Extraction")
        print("="*60)

        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        print(f"\n💻 Device: {self.device.upper()}")

        if self.device == "cuda":
            torch.cuda.empty_cache()
            print(f"   GPU: {torch.cuda.get_device_name(0)}")

        print(f"\n📦 Loading model...")
        self.processor = AutoProcessor.from_pretrained(
            model_path,
            local_files_only=True,
            trust_remote_code=True
        )

        self.model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
            model_path,
            torch_dtype=torch.float16 if self.device == "cuda" else torch.float32,
            device_map="auto",
            local_files_only=True,
            trust_remote_code=True,
            low_cpu_mem_usage=True
        )
        self.model.eval()
        print(f"✅ Model loaded")

    def extract_features(self, image_path):
        """Extract SPATIAL features (patch-level)"""
        try:
            image = Image.open(image_path).convert('RGB')
            if image.size != TARGET_SIZE:
                image = image.resize(TARGET_SIZE, Image.LANCZOS)

            with torch.no_grad():
                messages = [{
                    "role": "user",
                    "content": [
                        {"type": "image", "image": image},
                        {"type": "text", "text": "Image"}
                    ]
                }]

                text = self.processor.apply_chat_template(
                    messages, tokenize=False, add_generation_prompt=True
                )
                image_inputs, video_inputs = process_vision_info(messages)
                inputs = self.processor(
                    text=[text],
                    images=image_inputs,
                    videos=video_inputs,
                    padding=True,
                    return_tensors="pt"
                )

                inputs = {k: v.to(self.device) if isinstance(v, torch.Tensor) else v
                          for k, v in inputs.items()}

                outputs = self.model.model(
                    input_ids=inputs['input_ids'],
                    attention_mask=inputs['attention_mask'],
                    pixel_values=inputs.get('pixel_values'),
                    image_grid_thw=inputs.get('image_grid_thw'),
                    output_hidden_states=True
                )

                # SAVE SPATIAL FEATURES (not averaged!)
                last_hidden_state = outputs.last_hidden_state
                spatial_features = last_hidden_state.squeeze(0).cpu().numpy()

                features = {
                    'spatial_features': spatial_features,
                    'num_patches': spatial_features.shape[0],
                    'hidden_dim': spatial_features.shape[1]
                }

                return features

        except Exception as e:
            print(f"\n❌ Error: {e}")
            return None


def main():
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    print(f"\n🔍 Scanning {IMAGES_DIR}...")
    images_path = Path(IMAGES_DIR)

    if not images_path.exists():
        print(f"❌ Directory not found: {IMAGES_DIR}")
        return

    # Find all images
    image_extensions = {'.png', '.jpg', '.jpeg'}
    image_files = []
    for ext in image_extensions:
        image_files.extend(images_path.rglob(f"*{ext}"))

    print(f"✅ Found {len(image_files)} images")

    # Initialize extractor
    extractor = SpatialFeatureExtractor(MODEL_PATH)

    # Process all images with detailed progress tracking
    print(f"\n🔬 Extracting SPATIAL features...")
    print(f"{'='*80}")
    
    success_count = 0
    error_count = 0
    start_time = time.time()

    pbar = tqdm(
        image_files,
        desc="Processing",
        ncols=120,
        bar_format='{l_bar}{bar}| {n_fmt}/{total_fmt} [{elapsed}<{remaining}, {rate_fmt}]'
    )

    for idx, img_path in enumerate(pbar, 1):
        try:
            features = extractor.extract_features(img_path)

            if features is None:
                error_count += 1
                continue

            # Save with generator name in path
            generator_name = img_path.parent.name
            output_subdir = Path(OUTPUT_DIR) / generator_name
            output_subdir.mkdir(exist_ok=True, parents=True)
            
            output_file = output_subdir / f"{img_path.stem}.npz"
            np.savez_compressed(output_file, **features)

            success_count += 1
            
            # Calculate statistics
            elapsed_time = time.time() - start_time
            images_per_sec = idx / elapsed_time if elapsed_time > 0 else 0
            remaining_images = len(image_files) - idx
            eta_seconds = remaining_images / images_per_sec if images_per_sec > 0 else 0
            
            # Format ETA
            eta_str = time.strftime('%H:%M:%S', time.gmtime(eta_seconds))
            
            # Update progress bar with detailed info
            pbar.set_description(
                f"✅ {success_count} | ❌ {error_count} | "
                f"{images_per_sec:.2f} img/s | ETA: {eta_str}"
            )

        except Exception as e:
            error_count += 1
            
            # Update progress bar even on error
            elapsed_time = time.time() - start_time
            images_per_sec = idx / elapsed_time if elapsed_time > 0 else 0
            remaining_images = len(image_files) - idx
            eta_seconds = remaining_images / images_per_sec if images_per_sec > 0 else 0
            eta_str = time.strftime('%H:%M:%S', time.gmtime(eta_seconds))
            
            pbar.set_description(
                f"✅ {success_count} | ❌ {error_count} | "
                f"{images_per_sec:.2f} img/s | ETA: {eta_str}"
            )
            continue

    # Final summary
    total_time = time.time() - start_time
    print(f"\n{'='*80}")
    print(f"📊 PROCESSING SUMMARY")
    print(f"{'='*80}")
    print(f"✅ Successfully processed: {success_count} images")
    print(f"❌ Errors: {error_count} images")
    print(f"📈 Total images: {len(image_files)}")
    print(f"⏱️  Total time: {time.strftime('%H:%M:%S', time.gmtime(total_time))}")
    print(f"⚡ Average speed: {len(image_files)/total_time:.2f} images/second")
    print(f"📁 Output directory: {OUTPUT_DIR}")
    print(f"{'='*80}")


if __name__ == "__main__":
    main()
