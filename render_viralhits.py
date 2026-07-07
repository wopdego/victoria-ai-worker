import argparse, os, sys, json, subprocess, random, time

CINEMATIC_STYLES = [
    "cinematic lighting, volumetric fog, depth of field, 8k, hyperrealistic, shot on Arri Alexa, film grain",
    "studio lighting, softbox, professional product photography, clean background, high contrast",
    "golden hour lighting, warm tones, bokeh background, shallow depth of field, premium look",
    "neon lighting, cyberpunk aesthetic, vibrant colors, reflective surfaces, futuristic vibe",
    "minimalist, soft natural light, pastel tones, clean composition, modern aesthetic",
]

def detect_gpu():
    try:
        import torch
        if torch.cuda.is_available():
            gpu = torch.cuda.get_device_name(0)
            vram = torch.cuda.get_device_properties(0).total_memory / 1024**3
            print(f"[GPU] Detected: {gpu} ({vram:.1f} GB VRAM)")
            return True, f"{gpu} ({vram:.1f}GB)"
        else:
            print("[GPU] No CUDA GPU found")
            return False, "cpu"
    except ImportError:
        print("[GPU] PyTorch not installed")
        return False, "no_torch"

def generate_product_image(product_title, slug, price, output_path):
    has_gpu, gpu_info = detect_gpu()
    if not has_gpu:
        print(f"[IMAGE] No GPU available — creating placeholder")
        try:
            from PIL import Image, ImageDraw, ImageFont
            img = Image.new('RGB', (1024, 1024), (20, 20, 30))
            draw = ImageDraw.Draw(img)
            draw.text((512, 400), product_title[:40], fill=(255,255,255), anchor="mm")
            draw.text((512, 460), f"${price}", fill=(255,215,0), anchor="mm")
            draw.text((512, 520), "ViralHits Co", fill=(150,150,150), anchor="mm")
            img.save(output_path)
            print(f"[IMAGE] Placeholder saved: {output_path}")
            return output_path
        except ImportError:
            with open(output_path, 'wb') as f: f.write(b'')
            return output_path

    from diffusers import StableDiffusionXLPipeline
    import torch

    prompt_map = {
        "tiktok-shop-mastery": "TikTok shop interface on smartphone, viral products, digital commerce, energetic neon colors, motion blur",
        "ai-automation-agency": "futuristic AI control room, holographic displays, robot arms working, data streams, cinematic blue lighting",
        "ecommerce-automation-blueprint": "automated warehouse robots sorting packages, digital dashboard overlay, clean tech aesthetic",
        "shopify-scaling-system": "growing bar chart on business dashboard, green arrows trending up, money visualization, success concept",
        "12-week-launch-system": "calendar countdown with rocket launch, planning timeline, startup desk, colorful milestone markers",
        "social-media-automation-system": "floating social media icons connected by glowing lines, automated content dashboard, digital marketing",
        "digital-product-empire": "digital products floating in holographic space, laptop with passive income dashboard, clean minimal",
        "influencer-ugc-system": "professional content creator setup, ring light, smartphone on tripod, bright influencer studio",
        "dropshipping-finance-mastery": "crystal clear financial charts, growing investment graph, tax documents, business analytics",
        "ai-content-empire": "AI neural network creating content, text transforming into visuals, creative digital explosion",
        "ai-prompt-commerce-library": "glowing AI interface with flowing prompts, digital library shelves, creative tech atmosphere",
    }
    base_prompt = prompt_map.get(slug, f"{product_title}, professional product showcase, cinematic")
    style = random.choice(CINEMATIC_STYLES)
    full_prompt = f"{base_prompt}, {style}"
    negative = "blurry, low quality, deformed, watermark, text, logo, cartoon, anime, painting, 3d render, distorted, ugly, bad anatomy"

    print(f"[IMAGE] Loading SDXL...")
    pipe = StableDiffusionXLPipeline.from_pretrained(
        "stabilityai/stable-diffusion-xl-base-1.0",
        torch_dtype=torch.float16,
        variant="fp16",
        use_safetensors=True,
    ).to("cuda")
    pipe.enable_model_cpu_offload()

    print(f"[IMAGE] Generating: {product_title}")
    image = pipe(
        prompt=full_prompt,
        negative_prompt=negative,
        num_inference_steps=35,
        guidance_scale=7.5,
        width=1024,
        height=1024,
    ).images[0]

    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    image.save(output_path)
    print(f"[IMAGE] Saved: {output_path}")
    return output_path

def generate_product_video(image_path, slug, output_path):
    """Generate cinematic video from image using open source video models on Vast.ai GPU"""
    has_gpu, gpu_info = detect_gpu()
    if not has_gpu:
        print(f"[VIDEO] No GPU available — copy image as static video")
        try:
            from PIL import Image
            import numpy as np
            img = Image.open(image_path).resize((1024, 576))
            import imageio
            writer = imageio.get_writer(output_path, fps=6)
            for _ in range(30):
                writer.append_data(np.array(img))
            writer.close()
            print(f"[VIDEO] Static video saved: {output_path}")
            return output_path
        except ImportError:
            with open(output_path, 'wb') as f: f.write(b'')
            return output_path

    print(f"[VIDEO] Loading Stable Video Diffusion...")
    from diffusers import StableVideoDiffusionPipeline
    from diffusers.utils import load_image, export_to_video
    import torch

    try:
        pipe = StableVideoDiffusionPipeline.from_pretrained(
            "stabilityai/stable-video-diffusion-img2vid-xt",
            torch_dtype=torch.float16,
            variant="fp16",
        ).to("cuda")
        pipe.enable_model_cpu_offload()

        print(f"[VIDEO] Generating from image...")
        image = load_image(image_path)
        image = image.resize((1024, 576))

        frames = pipe(image, num_frames=25, decode_chunk_size=2).frames[0]

        os.makedirs(os.path.dirname(output_path), exist_ok=True)
        export_to_video(frames, output_path, fps=6)
        print(f"[VIDEO] Saved: {output_path}")
        return output_path
    except Exception as e:
        print(f"[VIDEO] SVD failed ({e}), trying AnimateDiff...")
        return generate_video_animatediff(image_path, output_path)

def generate_video_animatediff(image_path, output_path):
    """Fallback using AnimateDiff"""
    from diffusers import StableDiffusionPipeline, AnimateDiffPipeline
    from diffusers.utils import export_to_gif
    import torch

    try:
        pipe = AnimateDiffPipeline.from_pretrained(
            "emilianJR/epiCRealism",
            torch_dtype=torch.float16,
        ).to("cuda")
        pipe.enable_model_cpu_offload()

        from diffusers import MotionAdapter
        adapter = MotionAdapter.from_pretrained(
            "guoyww/animatediff-motion-adapter-v1-5",
            torch_dtype=torch.float16,
        )
        pipe.unet.load_state_dict(adapter)

        print(f"[VIDEO] AnimateDiff generating...")
        output = pipe(
            prompt="cinematic product showcase, smooth motion, professional lighting, high quality",
            negative_prompt="blurry, low quality, deformed",
            num_frames=16,
            guidance_scale=7.5,
        )
        frames = output.frames[0]

        os.makedirs(os.path.dirname(output_path), exist_ok=True)
        export_to_video(frames, output_path, fps=8)
        print(f"[VIDEO] AnimateDiff saved: {output_path}")
        return output_path
    except Exception as e:
        print(f"[VIDEO] All methods failed: {e}")
        return None

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--product", required=True)
    parser.add_argument("--slug", required=True)
    parser.add_argument("--price", type=float, default=0)
    parser.add_argument("--output-image", required=True)
    parser.add_argument("--output-video", default=None)
    parser.add_argument("--generate-video", action="store_true")
    args = parser.parse_args()

    print(f"\n{'='*60}")
    print(f"ViralHits AI Media Generator")
    print(f"Product: {args.product}")
    print(f"{'='*60}\n")

    img_path = generate_product_image(args.product, args.slug, args.price, args.output_image)
    if img_path:
        print(f"\n[RESULT] Image: {img_path}")

    if args.generate_video and args.output_video:
        vid_path = generate_product_video(img_path, args.slug, args.output_video)
        if vid_path:
            print(f"[RESULT] Video: {vid_path}")

    print(f"\n{'='*60}")
    print(f"Done")
    print(f"{'='*60}")

# Example usage:
# python render_viralhits.py --product "AI Business Automation Agency Launch Kit" --slug ai-automation-agency --price 797 --output-image output.png --generate-video --output-video output.mp4
