# Gaurang Ghadi
# CS 5330 Project 5
# April 2026 
# Project 5 Extension: live video digit recognition  
import sys
import torch
import torchvision
import cv2
import numpy as np
from train_mnist import MyNetwork 
# takes a ROI frame and converts to MNIST tensor 
def preprocess_roi(roi):
    # convert to grayscale
    gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY) 
    # blur to reduce noise 
    gray = cv2.GaussianBlur(gray, (5, 5), 0) 
    thresh = cv2.adaptiveThreshold(gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                                    cv2.THRESH_BINARY_INV, 11, 5) 
    # find where the digit is and add some padding
    coords = cv2.findNonZero(thresh)
    if coords is not None and len(coords) > 20:
        x, y, w, h = cv2.boundingRect(coords)
        # crop to just the digit with some padding
        pad = 20
        x1 = max(0, x - pad)
        y1 = max(0, y - pad)
        x2 = min(thresh.shape[1], x + w + pad)
        y2 = min(thresh.shape[0], y + h + pad)
        # make it square
        cx, cy = (x1 + x2) // 2, (y1 + y2) // 2
        sz = max(x2 - x1, y2 - y1) // 2
        x1 = max(0, cx - sz)
        y1 = max(0, cy - sz)
        x2 = min(thresh.shape[1], cx + sz)
        y2 = min(thresh.shape[0], cy + sz)
        cropped = thresh[y1:y2, x1:x2]
    else:
        cropped = thresh 
    # resize to 28x28
    resized = cv2.resize(cropped, (28, 28), interpolation=cv2.INTER_AREA) 
    # convert to tensor and normalize like MNIST
    transform = torchvision.transforms.Compose([
        torchvision.transforms.ToTensor(),
        torchvision.transforms.Normalize((0.1307,), (0.3081,))
    ])
    tensor = transform(resized).unsqueeze(0)
    return tensor, resized 
# get prediction and confidence from model
def predict_digit(model, device, tensor):
    model.eval()
    with torch.no_grad():
        output = model(tensor.to(device))
        probs = torch.exp(output)
        confidence, pred = probs.max(1)
    return pred.item(), confidence.item() 
# main function 
def main(argv): 
    device = torch.device("cpu") 
    # load trained model
    model = MyNetwork().to(device)
    model.load_state_dict(torch.load('mnist_model.pth', map_location=device))
    model.eval()
    print('Model loaded') 
    # open webcam 
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print('Could not open webcam')
        print('If running headless, this extension needs a physical webcam')
        return 
    print('Webcam opened - press q to quit')
    print('Hold a handwritten digit inside the green box') 
    # ROI box coordinates (center of frame)
    roi_size = 200
    roi_pad = 20 
    while True:
        ret, frame = cap.read()
        if not ret:
            break 
        h, w = frame.shape[:2] 
        x1 = w // 2 - roi_size // 2
        y1 = h // 2 - roi_size // 2
        x2 = x1 + roi_size
        y2 = y1 + roi_size 
        roi = frame[y1:y2, x1:x2]
        tensor, processed = preprocess_roi(roi) 
        pred, conf = predict_digit(model, device, tensor) 
        # draw ROI box
        cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2) 
        # draw prediction text
        label = f'Digit: {pred} ({conf*100:.1f}%)'
        cv2.putText(frame, label, (x1, y1 - 10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 0), 2) 
        processed_big = cv2.resize(processed, (100, 100), interpolation=cv2.INTER_NEAREST)
        processed_bgr = cv2.cvtColor(processed_big, cv2.COLOR_GRAY2BGR)
        frame[10:110, 10:110] = processed_bgr
        cv2.putText(frame, '28x28', (15, 125),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1) 
        # show confidence bar for all 10 digits
        with torch.no_grad():
            output = model(tensor.to(device))
            probs = torch.exp(output).squeeze().cpu().numpy() 
        bar_x = 10
        bar_y = 140
        for i in range(10):
            bar_w = int(probs[i] * 150)
            color = (0, 255, 0) if i == pred else (100, 100, 100)
            cv2.rectangle(frame, (bar_x, bar_y + i * 20),
                          (bar_x + bar_w, bar_y + i * 20 + 15), color, -1)
            cv2.putText(frame, str(i), (bar_x + bar_w + 5, bar_y + i * 20 + 12),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 255), 1) 
        cv2.putText(frame, 'Hold digit in green box | q to quit', (10, h - 15),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (200, 200, 200), 1) 
        cv2.imshow('Live Digit Recognition', frame) 
        key = cv2.waitKey(1) & 0xFF
        if key == ord('q'):
            break
        elif key == ord('s'):
            cv2.imwrite('live_digit_screenshot.png', frame)
            print('Screenshot saved') 
    cap.release()
    cv2.destroyAllWindows()
    print('Done') 
    return 
if __name__ == "__main__":
    main(sys.argv) 