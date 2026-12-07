#!/usr/bin/env python3
"""蒸馏用的素材，在 xps 上跑（~/ComfyUI/venv/bin/python gen_data.py <输出目录>）。

  tables/NNN.jpg     各种桌面的俯视照片（FLUX schnell 画的）——学「桌面被挡住的地方该长什么样」
  objects/NNN.jpg    各种桌上的小东西，浅灰底（FLUX schnell）
  interiors/NNN.png  老师（Qwen-Image-Edit，就是 yidao_server 的 /interior）给每样东西画的切面材质
  objects.json       每张图是什么东西

可以随时停、再跑会接着做（已经有的文件跳过）。先把 FLUX 的全画完再换 Qwen，省得来回换模型。
"""
import io
import json
import os
import random
import sys
import time

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "server"))
sys.path.insert(0, os.path.expanduser("~/yidao-server"))
import yidao_server as ys  # noqa: E402
from PIL import Image  # noqa: E402

TABLES = [
    "light oak wood", "dark walnut wood", "pine wood planks", "bamboo", "white laminate", "black laminate",
    "grey concrete", "white marble with grey veins", "black granite with speckles", "beige speckled terrazzo",
    "birch plywood", "weathered reclaimed wood planks", "cherry wood", "teak wood with visible grain",
    "matte white painted wood", "light grey linoleum", "green felt", "blue checkered tablecloth",
    "red and white gingham tablecloth", "plain linen tablecloth", "white tablecloth with subtle pattern",
    "brushed stainless steel", "glass over wood", "cork", "butcher block made of small wood strips",
    "herringbone parquet wood", "light maple wood", "grey slate stone", "white ceramic tiles with grout lines",
    "striped cotton tablecloth", "kraft paper covered", "pastel yellow laminate", "mahogany wood",
    "whitewashed wood planks", "dark grey felt desk mat on wood", "light ash wood with knots",
]
TABLE_STYLES = [
    "soft even daylight", "warm indoor lamp light", "cool overcast window light", "bright kitchen light",
    "dim evening light", "soft light with a gentle brightness gradient across the surface",
]

OBJECTS = [
    "red apple", "green apple", "orange", "lemon", "lime", "banana", "pear", "peach", "tomato", "potato",
    "onion", "avocado", "mango", "kiwi fruit", "small watermelon", "cucumber", "carrot", "eggplant",
    "bell pepper", "loaf of bread", "bread roll", "croissant", "bagel", "muffin", "donut", "block of cheese",
    "stick of butter", "bar of chocolate", "bar of soap", "boiled egg", "cupcake", "slice of cake",
    "cardboard box", "small shipping box", "cereal box", "tissue box", "milk carton", "juice carton",
    "soda can", "tin can of soup", "beer can", "plastic water bottle", "glass bottle", "ketchup bottle",
    "ceramic coffee mug", "paper coffee cup", "glass jar of jam", "tea box", "candle", "roll of tape",
    "tennis ball", "baseball", "rubber duck", "wooden toy block", "Rubik's cube", "plastic toy brick",
    "paperback book", "hardcover book", "notebook", "deck of playing cards", "eraser", "stapler",
    "computer mouse", "TV remote control", "smartphone", "wallet", "sunglasses case", "small potted cactus",
    "small flower pot", "pine cone", "rock", "brick", "block of wood", "sponge", "ball of yarn",
    "roll of toilet paper", "shoe", "baseball cap", "stuffed teddy bear", "piggy bank", "alarm clock",
    "salt shaker", "bowl", "sandwich", "burger", "sushi roll", "sausage", "block of tofu", "coconut",
    "pineapple", "pumpkin", "garlic bulb", "mushroom", "strawberry", "wedge of parmesan", "energy bar",
]


def flux(prompt, w, h, seed):
    wf = {
        "1": {"class_type": "CheckpointLoaderSimple", "inputs": {"ckpt_name": "flux1-schnell-fp8.safetensors"}},
        "2": {"class_type": "CLIPTextEncode", "inputs": {"clip": ["1", 1], "text": prompt}},
        "3": {"class_type": "CLIPTextEncode", "inputs": {"clip": ["1", 1], "text": ""}},
        "4": {"class_type": "EmptySD3LatentImage", "inputs": {"width": w, "height": h, "batch_size": 1}},
        "5": {"class_type": "KSampler",
              "inputs": {"model": ["1", 0], "seed": seed, "steps": 4, "cfg": 1.0, "sampler_name": "euler",
                         "scheduler": "simple", "positive": ["2", 0], "negative": ["3", 0],
                         "latent_image": ["4", 0], "denoise": 1.0}},
        "6": {"class_type": "VAEDecode", "inputs": {"samples": ["5", 0], "vae": ["1", 2]}},
        "16": {"class_type": "SaveImage", "inputs": {"images": ["6", 0], "filename_prefix": "yidao_data"}},
    }
    body = json.dumps({"prompt": wf, "client_id": "yidao"}).encode()
    reply = json.loads(ys.http("POST", "/prompt", body, {"Content-Type": "application/json"}))
    pid = reply["prompt_id"]
    while True:
        time.sleep(0.3)
        hist = json.loads(ys.http("GET", f"/history/{pid}"))
        if pid in hist:
            entry = hist[pid]
            if entry.get("status", {}).get("status_str") == "error":
                raise RuntimeError(json.dumps(entry["status"])[:600])
            img = entry["outputs"]["16"]["images"][0]
            q = ys.urllib.parse.urlencode({"filename": img["filename"], "subfolder": img.get("subfolder", ""),
                                           "type": img.get("type", "output")})
            return Image.open(io.BytesIO(ys.http("GET", "/view?" + q))).convert("RGB")


def main():
    out = sys.argv[1]
    n_tables = int(sys.argv[2]) if len(sys.argv) > 2 else 216
    n_objects = int(sys.argv[3]) if len(sys.argv) > 3 else 192
    for d in ("tables", "objects", "interiors"):
        os.makedirs(os.path.join(out, d), exist_ok=True)
    rnd = random.Random(1)
    t0 = time.time()
    for i in range(n_tables):
        p = os.path.join(out, "tables", f"{i:03d}.jpg")
        mat, style = TABLES[i % len(TABLES)], rnd.choice(TABLE_STYLES)
        if os.path.exists(p):
            continue
        prompt = (f"Top-down photo looking straight down at an empty {mat} table top filling the entire frame, "
                  f"flat surface texture, {style}, nothing on the table, no objects, no edges of the table visible, "
                  "realistic photograph, sharp focus")
        flux(prompt, 1024, 1024, 1000 + i).save(p, quality=93)
        if i % 20 == 0:
            print(f"桌面 {i}/{n_tables}  {time.time() - t0:.0f}s", flush=True)
    names = {}
    for i in range(n_objects):
        p = os.path.join(out, "objects", f"{i:03d}.jpg")
        name = OBJECTS[i % len(OBJECTS)]
        names[f"{i:03d}"] = name
        if os.path.exists(p):
            continue
        view = rnd.choice(["seen from slightly above", "seen from a high three-quarter angle", "seen from the side, slightly above"])
        prompt = (f"A photo of a single {name}, {view}, whole object centered, isolated on a plain flat light grey background, "
                  "no shadow, soft even light, realistic photograph")
        flux(prompt, 512, 512, 5000 + i).save(p, quality=93)
        if i % 20 == 0:
            print(f"物体 {i}/{n_objects}  {time.time() - t0:.0f}s", flush=True)
    json.dump(names, open(os.path.join(out, "objects.json"), "w"), indent=1)
    for i in range(n_objects):
        p = os.path.join(out, "interiors", f"{i:03d}.png")
        if os.path.exists(p):
            continue
        data = open(os.path.join(out, "objects", f"{i:03d}.jpg"), "rb").read()
        png, secs = ys.interior(data, size=256, seed=9000 + i)
        open(p, "wb").write(png)
        if i % 10 == 0:
            print(f"切面 {i}/{n_objects}  这张 {secs:.0f}s，累计 {time.time() - t0:.0f}s", flush=True)
    print("全部完成", flush=True)


if __name__ == "__main__":
    main()
