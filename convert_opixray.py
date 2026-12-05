import os
import glob
import xml.etree.ElementTree as ET
from shutil import copy2

CLASSES = [
    "Folding_Knife",
    "Straight_Knife",
    "Scissor",
    "Utility_Knife",
    "Multi-tool_Knife"
]

def convert_box(size, box):
    dw, dh = 1.0 / size[0], 1.0 / size[1]
    x = (box[0] + box[1]) / 2.0 * dw
    y = (box[2] + box[3]) / 2.0 * dh
    w = (box[1] - box[0]) * dw
    h = (box[3] - box[2]) * dh
    return (x, y, w, h)

def find_files(base_dir, extensions):
    files = []
    for ext in extensions:
        files.extend(glob.glob(os.path.join(base_dir, "**", f"*{ext}"), recursive=True))
    return files

def parse_txt_annotation(txt_path, img_w, img_h):
    yolo_lines = []
    with open(txt_path, "r") as f:
        for line in f:
            parts = line.strip().split()
            if len(parts) < 5:
                continue
            # Format: filename class_name xmin ymin xmax ymax OR class_name xmin ymin xmax ymax
            if parts[0] in CLASSES:
                cls_name = parts[0]
                coords = list(map(float, parts[1:5]))
            elif len(parts) >= 6 and parts[1] in CLASSES:
                cls_name = parts[1]
                coords = list(map(float, parts[2:6]))
            else:
                continue

            cls_id = CLASSES.index(cls_name)
            xmin, ymin, xmax, ymax = coords
            bb = convert_box((img_w, img_h), (xmin, xmax, ymin, ymax))
            yolo_lines.append(f"{cls_id} {' '.join(f'{v:.6f}' for v in bb)}")
    return yolo_lines

def parse_xml_annotation(xml_path):
    tree = ET.parse(xml_path)
    root = tree.getroot()
    size = root.find("size")
    w = int(size.find("width").text)
    h = int(size.find("height").text)

    yolo_lines = []
    for obj in root.findall("object"):
        cls_name = obj.find("name").text
        if cls_name not in CLASSES:
            continue
        cls_id = CLASSES.index(cls_name)
        xmlbox = obj.find("bndbox")
        b = (
            float(xmlbox.find("xmin").text),
            float(xmlbox.find("xmax").text),
            float(xmlbox.find("ymin").text),
            float(xmlbox.find("ymax").text),
        )
        bb = convert_box((w, h), b)
        yolo_lines.append(f"{cls_id} {' '.join(f'{v:.6f}' for v in bb)}")
    return yolo_lines

def process_split(split_dir, out_img_dir, out_lbl_dir):
    os.makedirs(out_img_dir, exist_ok=True)
    os.makedirs(out_lbl_dir, exist_ok=True)

    image_files = find_files(split_dir, [".jpg", ".jpeg", ".png", ".JPG", ".PNG"])
    annotation_files = find_files(split_dir, [".xml", ".txt"])

    # Map stem name -> annotation path
    ann_map = {}
    for ann in annotation_files:
        stem = os.path.splitext(os.path.basename(ann))[0]
        ann_map[stem] = ann

    converted_count = 0
    for img_path in image_files:
        filename = os.path.basename(img_path)
        stem = os.path.splitext(filename)[0]
        if stem not in ann_map:
            continue

        ann_path = ann_map[stem]
        if ann_path.endswith(".xml"):
            yolo_lines = parse_xml_annotation(ann_path)
        else:
            from PIL import Image
            with Image.open(img_path) as im:
                w, h = im.size
            yolo_lines = parse_txt_annotation(ann_path, w, h)

        if yolo_lines:
            copy2(img_path, os.path.join(out_img_dir, filename))
            with open(os.path.join(out_lbl_dir, f"{stem}.txt"), "w") as f:
                f.write("\n".join(yolo_lines))
            converted_count += 1

    print(f"[{split_dir}] -> Converted {converted_count} images into {out_img_dir}")

if __name__ == "__main__":
    process_split("data/OPIXray/train", "data/yolo/images/train", "data/yolo/labels/train")
    process_split("data/OPIXray/test", "data/yolo/images/val", "data/yolo/labels/val")
    print("Dataset conversion complete! Ready to run `python src/train.py`.")
