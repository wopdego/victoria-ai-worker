import argparse
import os
import subprocess
import sys

def generate_video(image_path, prompt, output_path, reference_path=None, duration=5):
    try:
        from diffusers import StableVideoDiffusionPipeline
        from diffusers.utils import load_image, export_to_video
        import torch

        print(f"[RENDER VIDEO] Loading SVD pipeline...")
        pipe = StableVideoDiffusionPipeline.from_pretrained(
            "stabilityai/stable-video-diffusion-img2vid-xt",
            torch_dtype=torch.float16,
            variant="fp16",
        ).to("cuda")

        print(f"[RENDER VIDEO] Generating video from image...")
        image = load_image(image_path)
        image = image.resize((1024, 576))

        frames = pipe(image, num_frames=duration * 6, decode_chunk_size=2).frames[0]

        os.makedirs(os.path.dirname(output_path), exist_ok=True)
        export_to_video(frames, output_path, fps=6)

        print(f"[RENDER VIDEO] Raw video saved: {output_path}")

        if reference_path and os.path.exists(reference_path):
            print(f"[RENDER VIDEO] Running face consistency swap...")
            face_swap_cmd = [
                sys.executable, "-m", "facefusion",
                "--source-paths", reference_path,
                "--target-path", output_path,
                "--output-path", output_path.replace(".mp4", "_faced.mp4"),
            ]
            try:
                subprocess.run(face_swap_cmd, check=True, timeout=120)
                if os.path.exists(output_path.replace(".mp4", "_faced.mp4")):
                    os.replace(output_path.replace(".mp4", "_faced.mp4"), output_path)
            except Exception as e:
                print(f"[RENDER VIDEO] Face swap failed (continuing without): {e}")

        print(f"[RENDER VIDEO] Final video: {output_path}")
        return output_path

    except ImportError:
        print("[RENDER VIDEO] SVD not available, using AnimateDiff fallback...")
        return generate_video_animatediff(image_path, prompt, output_path, duration)

def generate_video_animatediff(image_path, prompt, output_path, duration=5):
    from animatediff.pipeline import AnimationPipeline
    from diffusers import StableDiffusionPipeline
    import torch

    print(f"[RENDER VIDEO] Loading AnimateDiff pipeline...")
    base = StableDiffusionPipeline.from_pretrained(
        "runwayml/stable-diffusion-v1-5",
        torch_dtype=torch.float16,
    ).to("cuda")

    pipe = AnimationPipeline.from_pretrained(
        base,
        "guoyww/animatediff-motion-v1",
        torch_dtype=torch.float16,
    ).to("cuda")

    yuki_prefix = "photo of yuki, 20 year old asian girl, long black hair, "
    full_prompt = yuki_prefix + prompt + ", masterpiece, best quality, photorealistic"

    frames = pipe(
        prompt=full_prompt,
        num_frames=duration * 8,
        num_inference_steps=25,
    ).frames[0]

    os.makedirs(os.path.dirname(output_path), exist_ok=True)

    import imageio
    imageio.mimsave(output_path, frames, fps=8)
    print(f"[RENDER VIDEO] AnimateDiff video saved: {output_path}")
    return output_path

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--image", required=True)
    parser.add_argument("--prompt", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--reference", default=None)
    parser.add_argument("--duration", type=int, default=5)
    args = parser.parse_args()

    generate_video(args.image, args.prompt, args.output, args.reference, args.duration)
