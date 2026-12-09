import base64
import json
import os
import sys

os.environ.setdefault("PADDLE_PDX_DISABLE_MODEL_SOURCE_CHECK", "True")

import cv2  
import numpy as np  
from paddleocr import PaddleOCR  

ocr = PaddleOCR(
    text_detection_model_name=os.getenv("OCR_DET_MODEL", "PP-OCRv5_server_det"),
    text_recognition_model_name=os.getenv("OCR_MODEL", "PP-OCRv5_server_rec"),
    use_doc_orientation_classify=False,
    use_doc_unwarping=False,
    use_textline_orientation=False,
)


def reply(obj):
    sys.stdout.write("@@" + (obj if isinstance(obj, str) else json.dumps(obj)) + "\n")
    sys.stdout.flush()


reply("READY")
for line in sys.stdin:
    line = line.strip()
    if not line:
        continue
    try:
        img = cv2.imdecode(np.frombuffer(base64.b64decode(line), np.uint8), cv2.IMREAD_COLOR)
        res = ocr.predict(img)
        out = []
        if res:
            r = res[0]
            for t, s, b in zip(r["rec_texts"], r["rec_scores"], r["rec_boxes"]):
                out.append({"text": t, "score": float(s), "box": [float(v) for v in b]})
        reply(out)
    except Exception as e:  # keep worker alive
        reply([])
        sys.stderr.write(f"worker error: {e}\n")
