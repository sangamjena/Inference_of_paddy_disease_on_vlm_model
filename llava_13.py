#!/usr/bin/env python3
"""
LLaVA-Vicuna 13B Inference on Paddy Disease Images with 4-bit Quantization
"""

import os
import argparse
import random
import csv
import re
from pathlib import Path
from PIL import Image
import torch
import pandas as pd
from tqdm import tqdm
from transformers import AutoProcessor, LlavaNextForConditionalGeneration
from transformers import BitsAndBytesConfig
import torch
import os
import matplotlib.pyplot as plt
os.environ['PYTORCH_CUDA_ALLOC_CONF'] = 'expandable_segments:True'


# Clear unused memory from previous operations
torch.cuda.empty_cache()


IMAGE_EXTS = ("*.jpg", "*.jpeg", "*.png", "*.bmp", "*.tiff", "*.webp")

def normalize_text(s: str) -> str:
    s = s or ""
    s = s.replace("_", " ").lower()
    s = re.sub(r"[^a-z0-9 ]+", " ", s)
    s = re.sub(r"\s+", " ", s).strip()
    return s

def choose_images_from_dir(class_dir: Path, k: int, seed: int):
    files = []
    for ext in IMAGE_EXTS:
        files.extend(class_dir.rglob(ext))
    files = [f for f in files if f.is_file()]
    if not files:
        return []
    if len(files) <= k:
        return files
    random.Random(seed).shuffle(files)
    return files[:k]

def match_label_from_model_text(pred_text: str, class_labels: list):
    pred_norm = normalize_text(pred_text)
    label_norms = [normalize_text(l) for l in class_labels]
    for lab, lab_norm in zip(class_labels, label_norms):
        if lab_norm and lab_norm in pred_norm:
            return lab
    import difflib
    best = difflib.get_close_matches(pred_norm, label_norms, n=1, cutoff=0.5)
    if best:
        return class_labels[label_norms.index(best[0])]
    first = pred_norm.split()[0] if pred_norm.split() else ""
    if first:
        best = difflib.get_close_matches(first, label_norms, n=1, cutoff=0.5)
        if best:
            return class_labels[label_norms.index(best[0])]
    return None

def main(args):
    data_dir = Path(args.data_dir)
    if not data_dir.exists():
        raise SystemExit(f"{data_dir} does not exist.")
    class_dirs = sorted([p for p in data_dir.iterdir() if p.is_dir()])
    if not class_dirs:
        raise SystemExit("No subfolders found in data_dir.")

    labels = [d.name.replace("_", " ") for d in class_dirs]
    print("Labels (ground truth):", labels)

    seed = args.seed
    samples = []
    for d in class_dirs:
        chosen = choose_images_from_dir(d, args.samples_per_class, seed)
        if not chosen:
            print(f"Warning: no images found in {d}.")
        for c in chosen:
            samples.append({"image_path": str(c), "label": d.name.replace("_", " ")})

    print(f"Total images chosen: {len(samples)}")

    # --- Load LLaVA-Vicuna 13B model with 4-bit quantization ---
    model_name = args.model_name
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print("Using device:", device)

    processor = AutoProcessor.from_pretrained(model_name)

    # 4-bit Quantization Setup
    if args.quant.lower() == "4bit":
        print("Using 4-bit quantization for the model.")
        bnb_config = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_compute_dtype=torch.float16,
            bnb_4bit_quant_type="nf4"
        )
        model = LlavaNextForConditionalGeneration.from_pretrained(
            model_name,
            quantization_config=bnb_config,
            device_map="auto"
        )
    else:
        print("Using model without quantization.")
        model = AutoModelForConditionalGeneration.from_pretrained(
            model_name,
            torch_dtype=torch.float16,
            device_map="auto"
        )

    model.eval()

    # --- Inference ---
    out_rows = []
    correct = 0
    total = 0

    for sample in tqdm(samples, desc="Running inference"):
        img_path = sample["image_path"]
        gt = sample["label"]
        try:
            image = Image.open(img_path).convert("RGB")
        except Exception as e:
            print(f"Failed to open {img_path}: {e}")
            continue

        labels_text = ", ".join(labels)
        conversation = [
            {
                "role": "user",
                "content": [
                    {"type": "image"},  # placeholder
                    {"type": "text", "text": f"Which disease is shown? Choose exactly one label from: {labels_text}. Answer only with the label."}
                ],
            }
        ]

        # Apply chat template
        prompt = processor.apply_chat_template(conversation, add_generation_prompt=True)

        # Feed actual image
        inputs = processor(images=image, text=prompt, return_tensors="pt")
        device_map_device = next(model.parameters()).device
        inputs = {k: v.to(device_map_device) for k, v in inputs.items()}

        with torch.inference_mode():
            out_ids = model.generate(**inputs, max_new_tokens=64)

        pred_text = processor.decode(out_ids[0], skip_special_tokens=True)

        # --- Extract the assistant's answer only ---
        assistant_match = re.split(r'assistant[:\s]*', pred_text, flags=re.IGNORECASE)
        pred_label_text = assistant_match[-1] if assistant_match else pred_text
        pred_label_text = normalize_text(pred_label_text)

        # --- Match to the closest label ---
        pred_label = match_label_from_model_text(pred_label_text, labels)
        gt_norm = normalize_text(gt)
        pred_norm = normalize_text(pred_label) if pred_label else ""

        is_correct = (pred_norm == gt_norm)
        total += 1
        if is_correct:
            correct += 1

        out_rows.append({
            "image_path": img_path,
            "ground_truth": gt_norm,
            "pred_text": pred_text,
            "pred_label": pred_label if pred_label else "",
            "correct": is_correct
        })

        print(f"[{total}] GT={gt} → pred_label={pred_label} correct={is_correct}")

    # --- Save results ---
    out_csv = Path(args.output_csv)
    df = pd.DataFrame(out_rows)
    df.to_csv(out_csv, index=False)

    acc = (correct / total) if total else 0.0
    print(f"\nDone. Total {total} images. Accuracy = {acc*100:.2f}%")
    print("Predictions saved to", out_csv)





# Function for running inference on a new image with prompt and conversation structure
    def run_inference_on_new_image(model, processor, image_path, prompt, device, labels):
        # Open the new image
        try:
            image = Image.open(image_path).convert("RGB")
        except Exception as e:
            print(f"Failed to open {image_path}: {e}")
            return

        # --- Creating the conversation structure as you did in the inference loop ---
        labels_text = ", ".join(labels)
        conversation = [
            {
                "role": "user",
                "content": [
                    {"type": "image"},  # placeholder
                    {"type": "text", "text": f"""Look at the image carefully and answer the following questions step by step:

    1. What type of crop is shown in the image?
    2. Is the crop affected by any disease? (Yes/No)
    3. If affected, what is the exact name of the disease?
    4. What are the visible symptoms seen in the image? (List them clearly)
    5. What are the possible solutions or treatments to control or manage this disease? (Practical and concise)"""}
                ],
            }
        ]

        # Apply the chat template
        prompt = processor.apply_chat_template(conversation, add_generation_prompt=True)

        # Prepare the inputs for the model (image + prompt)
        inputs = processor(images=image, text=prompt, return_tensors="pt").to(device)

        # Get the correct device for the model
        device_map_device = next(model.parameters()).device
        inputs = {k: v.to(device_map_device) for k, v in inputs.items()}

        # --- Run inference ---
        with torch.inference_mode():  # Disable gradient computation during inference
            out_ids = model.generate(**inputs, max_new_tokens=512)

        # Decode the generated output to text
        pred_text = processor.decode(out_ids[0], skip_special_tokens=True)

        # Print the results
        print(f"Input Image: {image_path}")
        print(f"Prompt: {prompt}")
        print(f"Model Response: {pred_text.strip()}")

        # Optionally display the image
        plt.imshow(image)
        plt.axis("off")
        plt.title("Input Image", fontsize=12)
        plt.show()


    # --- Example usage after saving accuracy predictions ---

    # Define the new image and prompt
    new_image_path = "/home/user/SANGAM/100107.jpg"  # Replace with your image path
    new_prompt = """
    Look at the image carefully and answer the following questions step by step:

    1. What type of crop is shown in the image?
    2. Is the crop affected by any disease? (Yes/No)
    3. If affected, what is the exact name of the disease?
    4. What are the visible symptoms seen in the image? (List them clearly)
    5. What are the possible solutions or treatments to control or manage this disease? (Practical and concise)
    """

    # Assuming `model`, `processor`, `labels`, and `device` are already loaded
    run_inference_on_new_image(model, processor, new_image_path, new_prompt, device, labels)


    # Function for running inference on a new image with prompt and conversation structure
    def run_inference_on_new_image(model, processor, image_path, prompt, device, labels):
        # Open the new image
        try:
            image = Image.open(image_path).convert("RGB")
        except Exception as e:
            print(f"Failed to open {image_path}: {e}")
            return

        # --- Creating the conversation structure as you did in the inference loop ---
        labels_text = ", ".join(labels)
        conversation = [
            {
                "role": "user",
                "content": [
                    {"type": "image"},  # placeholder
                    {"type": "text", "text": f"""What type of disease shown in this image? give the answer to the point"""}
                ],
            }
        ]

        # Apply the chat template
        prompt = processor.apply_chat_template(conversation, add_generation_prompt=True)

        # Prepare the inputs for the model (image + prompt)
        inputs = processor(images=image, text=prompt, return_tensors="pt").to(device)

        # Get the correct device for the model
        device_map_device = next(model.parameters()).device
        inputs = {k: v.to(device_map_device) for k, v in inputs.items()}

        # --- Run inference ---
        with torch.inference_mode():  # Disable gradient computation during inference
            out_ids = model.generate(**inputs, max_new_tokens=512)

        # Decode the generated output to text
        pred_text = processor.decode(out_ids[0], skip_special_tokens=True)

        # Print the results
        print(f"Input Image: {image_path}")
        print(f"Prompt: {prompt}")
        print(f"Model Response: {pred_text.strip()}")

        # Optionally display the image
        plt.imshow(image)
        plt.axis("off")
        plt.title("Input Image", fontsize=12)
        plt.show()


    # --- Example usage after saving accuracy predictions ---

    # Define the new image and prompt
    new_image_path = "/home/user/SANGAM/100107.jpg"  # Replace with your image path
    new_prompt = """What type of disease shown in this image? give the answer to the point"""

    # Assuming `model`, `processor`, `labels`, and `device` are already loaded
    run_inference_on_new_image(model, processor, new_image_path, new_prompt, device, labels)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_dir", type=str, required=True, help="Folder with class subfolders")
    parser.add_argument("--model_name", type=str, default="llava-hf/llava-v1.6-vicuna-13b-hf", help="LLaVA 13B model")
    parser.add_argument("--samples_per_class", type=int, default=10)
    parser.add_argument("--quant", type=str, default="4bit", choices=["none", "4bit"], help="Quantization method")
    parser.add_argument("--seed", type=int, default=1234)
    parser.add_argument("--output_csv", type=str, default="predictions.csv")
    args = parser.parse_args()
    main(args)








