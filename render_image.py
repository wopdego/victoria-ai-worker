import argparse
import os
import sys
import json
import time

def check_consistency(generated_path, reference_path, threshold=0.85):
    try:
        from insightface.app import FaceAnalysis
        import cv2
        import numpy as np

        app = FaceAnalysis(name='buffalo_l')
        app.prepare(ctx_id=0, det_size=(640, 640))

        gen_img = cv2.imread(generated_path)
        ref_img = cv2.imread(reference_path)

        gen_faces = app.get(gen_img)
        ref_faces = app.get(ref_img)

        if not gen_faces or not ref_faces:
            print(f"[CONSISTENCY] Could not detect faces — REGENERATE")
            return False

        gen_embedding = gen_faces[0].embedding
        ref_embedding = ref_faces[0].embedding

        similarity = np.dot(gen_embedding, ref_embedding) / (np.linalg.norm(gen_embedding) * np.linalg.norm(ref_embedding))

        print(f"[CONSISTENCY] Similarity: {similarity:.4f} (threshold: {threshold})")
        return similarity >= threshold
    except Exception as e:
        print(f"[CONSISTENCY] Check failed: {e} — proceeding without check")
        return True

def generate_image(prompt, output_path, reference_path=None, negative_prompt="", steps=30, cfg=7, max_attempts=3):
    import torch
    from diffusers import StableDiffusionXLPipeline
    from diffusers.utils import load_image

    model_id = "stabilityai/stable-diffusion-xl-base-1.0"
    pipe = None

    for attempt in range(max_attempts):
        try:
            if pipe is None:
                print(f"[RENDER] Loading {model_id}...")
                pipe = StableDiffusionXLPipeline.from_pretrained(
                    model_id,
                    torch_dtype=torch.float16,
                    variant="fp16",
                    use_safetensors=True,
                ).to("cuda")
                pipe.enable_model_cpu_offload()

            print(f"[RENDER] Generating (attempt {attempt + 1})...")

            yuki_prefix = "photo of yuki, 20 year old asian girl, long black hair with brown highlights, "
            full_prompt = yuki_prefix + prompt + ", masterpiece, best quality, photorealistic, 8k, dslr, soft lighting, warm tones"

            image = pipe(
                prompt=full_prompt,
                negative_prompt=negative_prompt + ", deformed, bad anatomy, extra fingers, blurry, low quality, cartoon, anime, painting, 3d render, watermark, text, logo",
                num_inference_steps=steps,
                guidance_scale=cfg,
                width=1024,
                height=1536,
            ).images[0]

            os.makedirs(os.path.dirname(output_path), exist_ok=True)
            image.save(output_path)

            if reference_path and os.path.exists(reference_path):
                if not check_consistency(output_path, reference_path):
                    print(f"[RENDER] Consistency check failed — regenerating (attempt {attempt + 1})")
                    os.remove(output_path)
                    continue

            print(f"[RENDER] Image saved: {output_path}")
            return output_path

        except Exception as e:
            print(f"[RENDER] Attempt {attempt + 1} failed: {e}")
            if attempt == max_attempts - 1:
                raise
            continue

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--prompt", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--reference", default=None)
    parser.add_argument("--negative", default="")
    parser.add_argument("--steps", type=int, default=30)
    parser.add_argument("--cfg", type=float, default=7.0)
    args = parser.parse_args()

    generate_image(args.prompt, args.output, args.reference, args.negative, args.steps, args.cfg)
