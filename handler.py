import runpod
import os, sys, json, base64, io, traceback
from pathlib import Path

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE))

from render_viralhits import generate_product_image, generate_product_video
from render_image import generate_image as generate_yuki_image
from render_video import generate_video as generate_yuki_video

TEMP_DIR = Path("/dev/shm") if os.path.exists("/dev/shm") else HERE / "tmp"
TEMP_DIR.mkdir(exist_ok=True)

def handler(job):
    job_input = job["input"]
    task = job_input.get("task", "viralhits-image")

    try:
        if task == "viralhits-image":
            product = job_input["product"]
            slug = job_input.get("slug", "product")
            price = job_input.get("price", 0)
            out = str(TEMP_DIR / f"{slug}_{os.urandom(4).hex()}.png")
            path = generate_product_image(product, slug, price, out)
            with open(path, "rb") as f:
                b64 = base64.b64encode(f.read()).decode()
            os.remove(path)
            return {"image": b64, "format": "png", "width": 1024, "height": 1024}

        elif task == "viralhits-video":
            product = job_input["product"]
            slug = job_input.get("slug", "product")
            price = job_input.get("price", 0)
            img_out = str(TEMP_DIR / f"{slug}_img_{os.urandom(4).hex()}.png")
            vid_out = str(TEMP_DIR / f"{slug}_vid_{os.urandom(4).hex()}.mp4")
            img_path = generate_product_image(product, slug, price, img_out)
            vid_path = generate_product_video(img_path, slug, vid_out)
            result = {}
            if img_path and os.path.exists(img_path):
                with open(img_path, "rb") as f:
                    result["image"] = base64.b64encode(f.read()).decode()
                os.remove(img_path)
            if vid_path and os.path.exists(vid_path):
                with open(vid_path, "rb") as f:
                    result["video"] = base64.b64encode(f.read()).decode()
                os.remove(vid_path)
            return result

        elif task == "yuki-image":
            prompt = job_input["prompt"]
            out = str(TEMP_DIR / f"yuki_{os.urandom(4).hex()}.png")
            ref = job_input.get("reference")
            neg = job_input.get("negative", "")
            steps = job_input.get("steps", 30)
            cfg = job_input.get("cfg", 7.0)
            path = generate_yuki_image(prompt, out, ref, neg, steps, cfg)
            with open(path, "rb") as f:
                b64 = base64.b64encode(f.read()).decode()
            os.remove(path)
            return {"image": b64, "format": "png"}

        elif task == "yuki-video":
            prompt = job_input["prompt"]
            img_data = job_input.get("image_data")
            img_ext = job_input.get("image_ext", "png")
            img_path = str(TEMP_DIR / f"yuki_vid_input_{os.urandom(4).hex()}.{img_ext}")
            if img_data:
                with open(img_path, "wb") as f:
                    f.write(base64.b64decode(img_data))
            out = str(TEMP_DIR / f"yuki_vid_{os.urandom(4).hex()}.mp4")
            ref = job_input.get("reference")
            dur = job_input.get("duration", 5)
            path = generate_yuki_video(img_path, prompt, out, ref, dur)
            result = {}
            if path and os.path.exists(path):
                with open(path, "rb") as f:
                    result["video"] = base64.b64encode(f.read()).decode()
                os.remove(path)
            if os.path.exists(img_path):
                os.remove(img_path)
            return result

        elif task == "ping":
            import torch
            return {
                "status": "ok",
                "cuda": torch.cuda.is_available(),
                "device": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
                "vram_gb": round(torch.cuda.get_device_properties(0).total_memory / 1024**3, 1) if torch.cuda.is_available() else 0,
            }

        else:
            return {"error": f"Unknown task: {task}"}

    except Exception as e:
        return {"error": str(e), "traceback": traceback.format_exc()}

runpod.serverless.start({"handler": handler})
