"""
Post-processing on the CPU for the model types whose HEF returns raw outputs, used by
stream_detection.py, benchmark_video.py and nanodet_check.py.

NanoDet (compiled by us, see ../build_hef_fromExternalModel/README.md)
  The HEF has no NMS. It returns three outputs (52x52, 26x26, 13x13; strides 8, 16, 32) with 112
  channels each: 80 class logits and 4 x 8 box bins. Normalization is inside the HEF, so the input
  is the raw UINT8 image in BGR order, letterboxed to 416x416 as in the calibration (make_calib.py).
  Based on nanodet.py of the OpenCV Zoo (https://huggingface.co/opencv/object_detection_nanodet, Apache-2.0).

Pose (yolov8m_pose_h10, yolov8s_pose_h10)
  postproc_yolov8_pose from pose_utils.py (picamera2-examples, BSD-2-Clause, copied unchanged into this
  folder). Drawing as in pose.py of picamera2-examples.

Instance segmentation (yolov5n_seg_h10)
  Shortened implementation based on hailo-apps 26.10.0,
  hailo_apps/python/standalone_apps/instance_segmentation/post_process/postprocessing.py
  (_yolov5_decoding, non_max_suppression, process_mask); anchors, strides and IoU from its config.json.
  Differences: NMS per class with OpenCV (cv2.dnn.NMSBoxesBatched) instead of cython_nms, and only the
  best label per candidate.

  hailo-apps: MIT License, Copyright (c) 2024 Hailo (https://github.com/hailo-ai/hailo-apps/blob/main/LICENSE)

  Permission is hereby granted, free of charge, to any person obtaining a copy of this software and
  associated documentation files (the "Software"), to deal in the Software without restriction, including
  without limitation the rights to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
  copies of the Software, and to permit persons to whom the Software is furnished to do so, subject to the
  following conditions:
  The above copyright notice and this permission notice shall be included in all copies or substantial
  portions of the Software.
  THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR IMPLIED, INCLUDING BUT NOT
  LIMITED TO THE WARRANTIES OF MERCHANTABILITY, FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO
  EVENT SHALL THE AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER LIABILITY, WHETHER
  IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM, OUT OF OR IN CONNECTION WITH THE SOFTWARE OR
  THE USE OR OTHER DEALINGS IN THE SOFTWARE.
"""
import cv2
import numpy as np

from pose_utils import postproc_yolov8_pose

# 80 COCO classes, in the output order of the YOLO HEFs
COCO = ["person", "bicycle", "car", "motorcycle", "airplane", "bus", "train", "truck", "boat",
        "traffic light", "fire hydrant", "stop sign", "parking meter", "bench", "bird", "cat", "dog",
        "horse", "sheep", "cow", "elephant", "bear", "zebra", "giraffe", "backpack", "umbrella",
        "handbag", "tie", "suitcase", "frisbee", "skis", "snowboard", "sports ball", "kite",
        "baseball bat", "baseball glove", "skateboard", "surfboard", "tennis racket", "bottle",
        "wine glass", "cup", "fork", "knife", "spoon", "bowl", "banana", "apple", "sandwich", "orange",
        "broccoli", "carrot", "hot dog", "pizza", "donut", "cake", "chair", "couch", "potted plant",
        "bed", "dining table", "toilet", "tv", "laptop", "mouse", "remote", "keyboard", "cell phone",
        "microwave", "oven", "toaster", "sink", "refrigerator", "book", "clock", "vase", "scissors",
        "teddy bear", "hair drier", "toothbrush"]


# ---------------- NanoDet ----------------
NUM_CLASSES, REG_BINS = 80, 8


def _sigmoid_nd(x):
    return 1.0 / (1.0 + np.exp(-x))


def nanodet_preprocess(img, size, mode):
    """Return (input image, scale_x, scale_y, pad_x, pad_y)."""
    h, w = img.shape[:2]
    if mode == "stretch":
        return cv2.resize(img, (size, size)), size / w, size / h, 0, 0
    scale = min(size / w, size / h)                       # same geometry as make_calib.py (PIL there, OpenCV here)
    nw, nh = int(round(w * scale)), int(round(h * scale))
    canvas = np.zeros((size, size, 3), np.uint8)
    px, py = (size - nw) // 2, (size - nh) // 2
    canvas[py:py + nh, px:px + nw] = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_LINEAR)
    return canvas, scale, scale, px, py


def nanodet_decode(outputs, in_size, thr, iou=0.6):
    boxes, scores, classes = [], [], []
    for name, out in sorted(outputs.items(), key=lambda kv: -kv[1].shape[0]):
        h, w, c = out.shape
        stride = in_size // h
        flat = out.reshape(-1, c)
        cls, reg = flat[:, :NUM_CLASSES], flat[:, NUM_CLASSES:]
        prob = _sigmoid_nd(cls)
        cls_id, score = prob.argmax(1), prob.max(1)
        keep = score >= thr
        if not keep.any():
            continue
        reg = reg[keep].reshape(-1, 4, REG_BINS)
        reg = np.exp(reg - reg.max(-1, keepdims=True))
        reg /= reg.sum(-1, keepdims=True)
        dist = (reg * np.arange(REG_BINS)).sum(-1) * stride          # l, t, r, b in pixels
        ys, xs = np.divmod(np.arange(h * w)[keep], w)
        cx, cy = xs * stride + 0.5 * (stride - 1), ys * stride + 0.5 * (stride - 1)
        b = np.stack([cx - dist[:, 0], cy - dist[:, 1], cx + dist[:, 2], cy + dist[:, 3]], 1)
        boxes.append(np.clip(b, 0, in_size)); scores.append(score[keep]); classes.append(cls_id[keep])
    if not boxes:
        return []
    boxes, scores, classes = map(np.concatenate, (boxes, scores, classes))
    xywh = [[float(x1), float(y1), float(x2 - x1), float(y2 - y1)] for x1, y1, x2, y2 in boxes]
    idx = cv2.dnn.NMSBoxes(xywh, scores.tolist(), thr, iou)
    return [(boxes[i], float(scores[i]), int(classes[i])) for i in np.array(idx, dtype=int).flatten()]


# ---------------- Pose ----------------
JOINT_PAIRS = [[0, 1], [1, 3], [0, 2], [2, 4], [5, 6], [5, 7], [7, 9], [6, 8], [8, 10],
               [5, 11], [6, 12], [11, 12], [11, 13], [12, 14], [13, 15], [14, 16]]   # as in pose.py


def pose(raw, model_size, img, threshold, joint_threshold=0.5):
    """raw = dict from hailo.run(); model_size = (w, h); draws on img and returns the detections.
    Only square inputs (640x640): pose_utils expects (h, w) and fixed grid sizes 20/40/80."""
    # copy: postproc_yolov8_pose modifies the arrays it gets (in place)
    res = postproc_yolov8_pose(1, {k: np.array(v, copy=True) for k, v in raw.items()}, model_size)
    sx, sy = img.shape[1] / model_size[0], img.shape[0] / model_size[1]
    dets = []
    for box, score, kpts, kscore in zip(res["bboxes"][0], res["scores"][0], res["keypoints"][0], res["joint_scores"][0]):
        score = float(score[0])
        if score < threshold:
            continue
        p0, p1 = (int(box[0] * sx), int(box[1] * sy)), (int(box[2] * sx), int(box[3] * sy))
        cv2.rectangle(img, p0, p1, (255, 0, 0), 2)
        cv2.putText(img, f"person {score:.0%}", (p0[0] + 4, p0[1] + 20), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 0, 0), 2)
        pts = [(int(x * sx), int(y * sy)) for x, y in kpts.reshape(17, 2)]
        vis = kscore.reshape(17) > joint_threshold
        for a, b in JOINT_PAIRS:
            if vis[a] and vis[b]:
                cv2.line(img, pts[a], pts[b], (255, 0, 255), 3)
        for p, v in zip(pts, vis):
            if v:
                cv2.circle(img, p, 4, (0, 255, 255), -1)
        dets.append({"label": "person", "score": round(score, 2), "joints": int(vis.sum())})
    return dets


# ---------------- Instance segmentation YOLOv5-seg ----------------
SEG_STRIDES = [8, 16, 32]                                                    # config.json "v5"
SEG_ANCHORS = [[10, 13, 16, 30, 33, 23], [30, 61, 62, 45, 59, 119], [116, 90, 156, 198, 373, 326]]
SEG_IOU, SEG_MASK_THR, SEG_ALPHA = 0.6, 0.4, 0.5                             # nms_iou_thresh, mask_thresh, mask_alpha
_COLORS = np.random.default_rng(3).integers(60, 255, (80, 3)).tolist()


def _sig(x):
    return 1.0 / (1.0 + np.exp(-x))


def _decode_v5(o, stride, anchors_px, nc, obj_thr=0.0):
    """o: raw (H, W, 3*(5+nc+32)) -> (N, 5+nc+32) with xywh in pixels, obj/cls after sigmoid, raw mask coefficients.
    Same maths as _yolov5_decoding (hailo-apps); for speed, only candidates with objectness > obj_thr."""
    h, w, c = o.shape
    na = len(anchors_px)
    o = o.reshape(-1, c // na)                                               # order (y, x, anchor)
    keep = np.nonzero(_sig(o[:, 4]) > obj_thr)[0]
    o = o[keep].astype(np.float32)
    a = keep % na
    gx, gy = (keep // na) % w, (keep // na) // w
    grid = np.stack([gx, gy], 1) - 0.5                                       # as _make_grid (x, y) - 0.5
    xy = (_sig(o[:, 0:2]) * 2 + grid) * stride
    wh = (_sig(o[:, 2:4]) * 2) ** 2 * np.asarray(anchors_px, np.float32)[a]
    conf = _sig(o[:, 4:5 + nc])
    return np.concatenate([xy, wh, conf, o[:, 5 + nc:]], 1)


def segmentation(raw, model_size, img, threshold, nc=80, max_draw=20, labels=None):
    outs = {np.asarray(v).shape[:2]: np.asarray(v) for v in raw.values()}
    protos = outs[(160, 160)].astype(np.float32)                             # (160, 160, 32)
    mw, mh = model_size
    preds = []
    for s, anc in zip(SEG_STRIDES, SEG_ANCHORS):
        anchors_px = np.array(anc, np.float32).reshape(-1, 2)
        preds.append(_decode_v5(outs[(mh // s, mw // s)], s, anchors_px, nc, obj_thr=threshold))
    p = np.concatenate(preds)
    p = p[p[:, 4] > threshold]
    if not len(p):
        return []
    cls = p[:, 5:5 + nc] * p[:, 4:5]                                         # confidence = objectness x class
    cid, sc = cls.argmax(1), cls.max(1)
    k = sc > threshold
    p, cid, sc = p[k], cid[k], sc[k]
    if not len(p):
        return []
    xywh = np.stack([p[:, 0] - p[:, 2] / 2, p[:, 1] - p[:, 3] / 2, p[:, 2], p[:, 3]], 1)
    idx = np.array(cv2.dnn.NMSBoxesBatched(xywh.tolist(), sc.tolist(), cid.tolist(), threshold, SEG_IOU), dtype=int).flatten()
    idx = idx[np.argsort(-sc[idx])][:max_draw]

    ih, iw = img.shape[:2]
    sx, sy = iw / mw, ih / mh
    coef = p[idx, 5 + nc:]
    masks = _sig(coef @ protos.reshape(-1, protos.shape[-1]).T).reshape(-1, 160, 160)   # as process_mask
    overlay = img.copy()
    dets = []
    pw, ph = protos.shape[1] / mw, protos.shape[0] / mh                      # model -> prototype grid (160)
    for m, i in zip(masks, idx):
        x1, y1, w, h = xywh[i]
        bx = np.array([x1, y1, x1 + w, y1 + h])
        X1, Y1, X2, Y2 = (np.clip(bx * [sx, sy, sx, sy], 0, [iw, ih, iw, ih])).astype(int)
        col = _COLORS[int(cid[i])]
        # faster than upscaling the whole mask: only the part inside the box (same as crop_mask + upsampling)
        a1, b1 = int(np.clip(bx[0] * pw, 0, 159)), int(np.clip(bx[1] * ph, 0, 159))
        a2, b2 = int(np.clip(np.ceil(bx[2] * pw), a1 + 1, 160)), int(np.clip(np.ceil(bx[3] * ph), b1 + 1, 160))
        if X2 > X1 and Y2 > Y1:
            sub = cv2.resize(m[b1:b2, a1:a2], (X2 - X1, Y2 - Y1), interpolation=cv2.INTER_LINEAR) > SEG_MASK_THR
            overlay[Y1:Y2, X1:X2][sub] = col
        name = labels[int(cid[i])] if labels else str(int(cid[i]))
        dets.append({"label": name, "score": round(float(sc[i]), 2), "_draw": (X1, Y1, X2, Y2, col)})
    cv2.addWeighted(overlay, SEG_ALPHA, img, 1 - SEG_ALPHA, 0, dst=img)      # masks first, then boxes and text
    for d in dets:
        X1, Y1, X2, Y2, col = d.pop("_draw")
        cv2.rectangle(img, (X1, Y1), (X2, Y2), col, 2)
        cv2.putText(img, f"{d['label']} {d['score']:.0%}", (X1 + 4, Y1 + 20), cv2.FONT_HERSHEY_SIMPLEX, 0.6, col, 2)
    return dets
