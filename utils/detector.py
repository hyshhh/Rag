"""
Ship Detection Module
======================
Wraps YOLOv8 for ship detection in images.
Crops detected ship regions for downstream recognition.
"""

import os
from pathlib import Path
from ultralytics import YOLO


class ShipDetector:
    """Detect ships in images using YOLOv8."""

    # COCO class IDs that correspond to watercraft
    SHIP_CLASSES = {8: "boat"}  # class 8 = boat in COCO

    def __init__(self, model_path: str = "yolov8n.pt",
                 confidence: float = 0.35,
                 device: str = ""):
        """
        Args:
            model_path: path to YOLOv8 weights (auto-downloaded if not found)
            confidence: detection confidence threshold
            device: 'cpu', 'cuda:0', or '' for auto
        """
        self.model = YOLO(model_path)
        self.confidence = confidence
        if device:
            self.model.to(device)

    def detect(self, image_path: str, save_crops: bool = True,
               output_dir: str = "crops") -> list:
        """
        Detect ships in an image and return crop info.

        Returns:
            List of dicts: { bbox, confidence, class_name, crop_path }
        """
        Path(output_dir).mkdir(parents=True, exist_ok=True)
        results = self.model(image_path, conf=self.confidence, verbose=False)[0]

        detections = []
        img_stem = Path(image_path).stem

        for i, box in enumerate(results.boxes):
            cls_id = int(box.cls)
            conf = float(box.conf)

            # keep all detections or filter to ship-like classes
            x1, y1, x2, y2 = map(int, box.xyxy[0].tolist())
            crop_path = ""

            if save_crops:
                import cv2
                img = cv2.imread(image_path)
                crop = img[y1:y2, x1:x2]
                crop_path = os.path.join(output_dir, f"{img_stem}_ship_{i}.jpg")
                cv2.imwrite(crop_path, crop)

            detections.append({
                "bbox": [x1, y1, x2, y2],
                "confidence": conf,
                "class_id": cls_id,
                "class_name": self.model.names.get(cls_id, "unknown"),
                "crop_path": crop_path,
            })

        print(f"[Detector] Found {len(detections)} objects in {image_path}")
        return detections
