import cv2
import os

mask_root = "metal_nut/ground_truth"
image_root = "metal_nut/test"
output_root = "metal_nut/labels"

os.makedirs(output_root, exist_ok=True)

class_dict = {
    "bent": 0,
    "color": 1,
    "flip": 2,
    "scratch": 3
}

for defect_type in class_dict.keys():
    mask_dir = os.path.join(mask_root, defect_type)
    image_dir = os.path.join(image_root, defect_type)
    label_dir = os.path.join(output_root, defect_type)
    os.makedirs(label_dir, exist_ok=True)

    for mask_file in os.listdir(mask_dir):
        if not mask_file.endswith(".png"):
            continue

        # 이미지와 mask 파일 경로
        mask_path = os.path.join(mask_dir, mask_file)
        image_path = os.path.join(image_dir, mask_file.replace("_mask", ""))  # mask 이름과 이미지 이름 매칭 필요

        # mask 읽기
        mask = cv2.imread(mask_path, 0)
        h, w = mask.shape

        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        label_lines = []

        for cnt in contours:
            x, y, bw, bh = cv2.boundingRect(cnt)
            # YOLO normalized format
            x_center = (x + bw/2) / w
            y_center = (y + bh/2) / h
            norm_w = bw / w
            norm_h = bh / h
            class_id = class_dict[defect_type]

            label_lines.append(f"{class_id} {x_center} {y_center} {norm_w} {norm_h}")

        # YOLO txt 저장
        txt_path = os.path.join(label_dir, mask_file.replace("_mask.png", ".txt"))
        with open(txt_path, "w") as f:
            f.write("\n".join(label_lines))
