# Gaurang Ghadi
# CS 5330 Final Project
# April 2026 
# Final Project Extension D: live webcam classification demo 
import sys
import time
import numpy as np
import torch
import torch.nn.functional as F
import cv2 
from train_gtsrb import CustomCNN
from explore_data import CLASS_NAMES 
MODEL_PATH = 'gtsrb_cnn_model.pth'
CONFIDENCE_THRESHOLD = 0.4 
IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32) 
# convert a BGR crop to the normalized 
def preprocess(bgr_crop):
    rgb = cv2.cvtColor(bgr_crop, cv2.COLOR_BGR2RGB)
    rgb = cv2.resize(rgb, (32, 32), interpolation=cv2.INTER_AREA)
    rgb = rgb.astype(np.float32) / 255.0
    rgb = (rgb - IMAGENET_MEAN) / IMAGENET_STD
    tensor = torch.from_numpy(rgb.transpose(2, 0, 1)).unsqueeze(0)
    return tensor 
# draw prediction overlay 
def draw_overlay(frame, box, top_pred, top_conf, runner, fps):
    x1, y1, x2, y2 = box
    cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2) 
    if top_conf >= CONFIDENCE_THRESHOLD:
        label = f'{top_pred}  ({top_conf*100:.1f}%)'
        color = (0, 255, 0)
    else:
        label = f'uncertain  (top: {top_pred} @ {top_conf*100:.1f}%)'
        color = (0, 165, 255) 
    cv2.rectangle(frame, (x1, y1 - 34), (x2, y1), color, -1)
    cv2.putText(frame, label, (x1 + 6, y1 - 10),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 2) 
    cv2.putText(frame, f'2nd: {runner[0]} @ {runner[1]*100:.1f}%',
                (x1, y2 + 22), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1) 
    cv2.putText(frame, f'{fps:.1f} FPS  |  CPU  |  custom CNN 310K params',
                (10, frame.shape[0] - 15),
                cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 0), 1) 
    cv2.putText(frame, 'q: quit   +/-: resize box   space: freeze',
                (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1) 
# main function
def main(argv):
    print('Loading model...')
    model = CustomCNN()
    model.load_state_dict(torch.load(MODEL_PATH, map_location='cpu'))
    model.eval() 
    print('Opening webcam... (press q to quit)')
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print('ERROR: could not open webcam. Try VideoCapture(1) for external cameras.')
        return 
    box_size = 300
    last_time = time.time()
    smoothed_fps = 0.0 
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        h, w = frame.shape[:2] 
        cx, cy = w // 2, h // 2
        half = box_size // 2
        x1, y1 = max(cx - half, 0), max(cy - half, 0)
        x2, y2 = min(cx + half, w), min(cy + half, h)
        crop = frame[y1:y2, x1:x2] 
        with torch.no_grad():
            log_probs = model(preprocess(crop))
            probs = torch.exp(log_probs)[0] 
        top2_vals, top2_idx = probs.topk(2)
        top_conf = float(top2_vals[0])
        top_name = CLASS_NAMES[int(top2_idx[0])]
        runner = (CLASS_NAMES[int(top2_idx[1])], float(top2_vals[1])) 
        now = time.time()
        dt = now - last_time
        last_time = now
        smoothed_fps = 0.9 * smoothed_fps + 0.1 * (1.0 / dt if dt > 0 else 0) 
        draw_overlay(frame, (x1, y1, x2, y2), top_name, top_conf,
                     runner, smoothed_fps)
        cv2.imshow('GTSRB live demo (q to quit)', frame) 
        key = cv2.waitKey(1) & 0xFF
        if key == ord('q'):
            break
        if key in (ord('+'), ord('=')):
            box_size = min(box_size + 20, min(w, h))
        if key == ord('-'):
            box_size = max(box_size - 20, 60)
        if key == ord(' '):
            cv2.waitKey(2000) 
    cap.release()
    cv2.destroyAllWindows()
    return 
if __name__ == '__main__':
    main(sys.argv)




