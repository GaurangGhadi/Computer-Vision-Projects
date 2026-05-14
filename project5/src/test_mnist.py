# Gaurang Ghadi
# CS 5330 Project 5
# April 2026 
# Project 5: load trained model, test on test set and custom handwritten digits 
import sys
import os
import torch
import torchvision
import matplotlib.pyplot as plt
import numpy as np
from train_mnist import MyNetwork 
# runs model on first 10 test examples, prints outputs
def test_first_ten(model, device, test_loader):
    model.eval()
    examples = enumerate(test_loader)
    batch_idx, (data, targets) = next(examples) 
    with torch.no_grad():
        output = model(data[:10].to(device)) 
    print(f'{"Idx":<5} {"Output Values":<65} {"Pred":<6} {"Label":<6} {"Match"}')
    print('-' * 90)
    for i in range(10):
        vals = output[i].cpu().numpy()
        vals_str = ' '.join([f'{v:.2f}' for v in vals])  # 2 decimal places
        pred = output[i].argmax().item()
        label = targets[i].item()
        match = '✓' if pred == label else '✗'
        print(f'{i:<5} {vals_str:<65} {pred:<6} {label:<6} {match}') 
    # plot 
    fig, axes = plt.subplots(3, 3, figsize=(6, 6))
    for i in range(9):
        ax = axes[i // 3][i % 3]
        ax.imshow(data[i][0], cmap='gray')
        pred = output[i].argmax().item()
        ax.set_title(f'Prediction: {pred}')
        ax.set_xticks([])
        ax.set_yticks([])
    plt.tight_layout()
    plt.savefig('predictions_3x3.png')
    plt.show() 
# loads handwritten digit images and runs thru network 
def test_handwritten(model, device, img_dir):
    import cv2
    model.eval()
    transform = torchvision.transforms.Compose([
        torchvision.transforms.ToTensor(),
        torchvision.transforms.Normalize((0.1307,), (0.3081,))
    ]) 
    results = []
    files = sorted([f for f in os.listdir(img_dir) if f.endswith(('.png', '.jpg', '.jpeg'))]) 
    for fname in files:
        path = os.path.join(img_dir, fname)
        img = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
        if img is None:
            print(f'Could not read {fname}')
            continue 
        # resize to 28x28
        img = cv2.resize(img, (28, 28), interpolation=cv2.INTER_AREA) 
        # check if digits are dark on light background (need to invert) 
        if np.mean(img) > 127:
            img = 255 - img 
        img_tensor = transform(img).unsqueeze(0).to(device) 
        with torch.no_grad():
            output = model(img_tensor)
        pred = output.argmax(dim=1).item()
        results.append((fname, img, pred))
        print(f'{fname}: predicted {pred}') 
    # plot 
    if results:
        n = len(results)
        cols = min(5, n)
        rows = (n + cols - 1) // cols
        fig, axes = plt.subplots(rows, cols, figsize=(2.5 * cols, 3 * rows))
        if n == 1:
            axes = np.array([[axes]])
        axes = np.atleast_2d(axes) 
        for i, (fname, img, pred) in enumerate(results):
            axes[i // cols][i % cols].imshow(img, cmap='gray')
            axes[i // cols][i % cols].set_title(f'Pred: {pred}')
            axes[i // cols][i % cols].set_xticks([])
            axes[i // cols][i % cols].set_yticks([]) 
        for i in range(n, rows * cols):
            axes[i // cols][i % cols].axis('off') 
        plt.tight_layout()
        plt.savefig('handwritten_results.png')
        plt.show() 
# main function
def main(argv): 
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu") 
    # load model
    model = MyNetwork().to(device)
    model.load_state_dict(torch.load('mnist_model.pth', map_location=device))
    model.eval()
    print('Model loaded successfully')
    print() 
    transform = torchvision.transforms.Compose([
        torchvision.transforms.ToTensor(),
        torchvision.transforms.Normalize((0.1307,), (0.3081,))
    ])
    test_set = torchvision.datasets.MNIST('data', train=False, download=True, transform=transform)
    test_loader = torch.utils.data.DataLoader(test_set, batch_size=1000, shuffle=False) 
    # test first 10
    print('=== First 10 test examples ===')
    test_first_ten(model, device, test_loader) 
    # test handwritten digits 
    if len(argv) > 1 and os.path.isdir(argv[1]):
        print(f'\n=== Testing handwritten digits from {argv[1]} ===')
        test_handwritten(model, device, argv[1])
    else:
        print('\nTo test handwritten digits, pass the directory as argument:')
        print('  python test_mnist.py path/to/handwritten/') 
    return 
if __name__ == "__main__":
    main(sys.argv) 

     