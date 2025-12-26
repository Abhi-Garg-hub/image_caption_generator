import json
from collections import defaultdict

INPUT_FILE = "captions.txt"
OUTPUT_FILE = "data/captions.json"

captions = defaultdict(list)

with open(INPUT_FILE, "r", encoding="utf-8") as f:
    for line in f:
        line = line.strip()
        if not line:
            continue

        # Case 1: image.jpg#0<TAB>caption
        if "\t" in line:
            left, caption = line.split("\t", 1)
            image_name = left.split("#")[0]

        # Case 2: image.jpg,caption
        elif "," in line:
            image_name, caption = line.split(",", 1)

        else:
            continue

        captions[image_name.strip()].append(caption.strip().lower())

with open(OUTPUT_FILE, "w", encoding="utf-8") as f:
    json.dump(captions, f, indent=2)

print(f"✅ Converted {len(captions)} images into captions.json")
