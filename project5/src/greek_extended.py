# Gaurang Ghadi
# CS 5330 Project 5
# April 2026 
# Project 5 Extension: more greek letters beyond alpha, beta, gamma 
import sys
import os
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
import torchvision
import matplotlib.pyplot as plt
import numpy as np
from train_mnist import MyNetwork 
# transform from the base task 
class GreekTransform:
    def __init__(self):
        pass 
    def __call__(self, x):
        x = torchvision.transforms.functional.rgb_to_grayscale(x)
        x = torchvision.transforms.functional.affine(x, 0, (0, 0), 36/128, 0)
        x = torchvision.transforms.functional.center_crop(x, (28, 28))
        return torchvision.transforms.functional.invert(x) 
# train one epoch, return loss and acc 
def train_epoch(model, device, loader, optimizer):
    model.train()
    total_loss = 0
    correct = 0
    total = 0
    for data, target in loader:
        data, target = data.to(device), target.to(device)
        optimizer.zero_grad()
        output = model(data)
        loss = F.nll_loss(output, target)
        loss.backward()
        optimizer.step()
        total_loss += loss.item()
        pred = output.argmax(dim=1)
        correct += pred.eq(target).sum().item()
        total += len(data)
    return total_loss / len(loader), 100. * correct / total 
# test on custom images 
def test_custom(model, device, img_dir, class_names):
    import cv2
    model.eval()
    transform = torchvision.transforms.Compose([
        torchvision.transforms.ToTensor(),
        GreekTransform(),
        torchvision.transforms.Normalize((0.1307,), (0.3081,))
    ]) 
    results = []
    files = sorted([f for f in os.listdir(img_dir) if f.endswith(('.png', '.jpg', '.jpeg'))]) 
    for fname in files:
        path = os.path.join(img_dir, fname)
        img = cv2.imread(path)
        if img is None:
            continue
        img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        from PIL import Image
        pil_img = Image.fromarray(img_rgb)
        img_tensor = transform(pil_img).unsqueeze(0).to(device) 
        with torch.no_grad():
            output = model(img_tensor)
        pred = output.argmax(dim=1).item()
        label = class_names[pred] if pred < len(class_names) else f'class_{pred}'
        results.append((fname, img, label))
        print(f'{fname}: predicted {label}') 
    if results:
        n = len(results)
        cols = min(5, n)
        rows = (n + cols - 1) // cols
        fig, axes = plt.subplots(rows, cols, figsize=(3 * cols, 3.5 * rows))
        if rows == 1 and cols == 1:
            axes = [[axes]]
        elif rows == 1:
            axes = [list(axes)]
        elif cols == 1:
            axes = [[ax] for ax in axes] 
        for i, (fname, img, label) in enumerate(results):
            r, c = i // cols, i % cols
            axes[r][c].imshow(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
            axes[r][c].set_title(f'Pred: {label}')
            axes[r][c].set_xticks([])
            axes[r][c].set_yticks([])
        for i in range(n, rows * cols):
            r, c = i // cols, i % cols
            axes[r][c].axis('off')

        plt.tight_layout()
        plt.savefig('greek_extended_results.png')
        plt.show() 
# main function
def main(argv): 
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu") 
    training_set_path = 'greek_train' 
    if not os.path.isdir(training_set_path):
        print(f'Greek training data not found at {training_set_path}')
        return 
    # auto-detect classes from subfolders
    class_names = sorted([d for d in os.listdir(training_set_path)
                          if os.path.isdir(os.path.join(training_set_path, d))
                          and not d.startswith('.')])
    num_classes = len(class_names) 
    # count images per class
    total_images = 0
    for cls in class_names:
        cls_path = os.path.join(training_set_path, cls)
        n_imgs = len([f for f in os.listdir(cls_path) if f.endswith(('.png', '.jpg', '.jpeg'))])
        print(f'  {cls}: {n_imgs} images')
        total_images += n_imgs 
    print(f'\nDetected {num_classes} classes: {class_names}')
    print(f'Total images: {total_images}') 
    # load pretrained model and adapt
    model = MyNetwork().to(device)
    model.load_state_dict(torch.load('mnist_model.pth', map_location=device)) 
    for param in model.parameters():
        param.requires_grad = False 
    # replace last layer with correct number of outputs
    model.fc2 = nn.Linear(50, num_classes)
    model = model.to(device) 
    print(f'\nModified model (fc2 -> {num_classes} classes):')
    print(model) 
    greek_train = torch.utils.data.DataLoader(
        torchvision.datasets.ImageFolder(
            training_set_path,
            transform=torchvision.transforms.Compose([
                torchvision.transforms.ToTensor(),
                GreekTransform(),
                torchvision.transforms.Normalize((0.1307,), (0.3081,))
            ])
        ),
        batch_size=5,
        shuffle=True
    ) 
    dataset_classes = greek_train.dataset.classes
    print(f'ImageFolder class order: {dataset_classes}') 
    optimizer = optim.SGD(model.fc2.parameters(), lr=0.01, momentum=0.5) 
    # train 
    n_epochs = 150
    losses = []
    accs = [] 
    for epoch in range(1, n_epochs + 1):
        loss, acc = train_epoch(model, device, greek_train, optimizer)
        losses.append(loss)
        accs.append(acc)
        if epoch % 10 == 0 or acc >= 100.0:
            print(f'Epoch {epoch}: loss={loss:.4f}, acc={acc:.1f}%')
        if acc >= 100.0:
            print(f'Perfect accuracy reached at epoch {epoch}!')
            break 
    # plot training
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 4))
    ep_range = range(1, len(losses) + 1)
    ax1.plot(ep_range, losses, color='purple')
    ax1.set_xlabel('Epoch')
    ax1.set_ylabel('Loss')
    ax1.set_title(f'Greek Letters Training Loss ({num_classes} classes)') 
    ax2.plot(ep_range, accs, color='teal')
    ax2.set_xlabel('Epoch')
    ax2.set_ylabel('Accuracy (%)')
    ax2.set_title(f'Greek Letters Training Accuracy ({num_classes} classes)') 
    plt.tight_layout()
    plt.savefig('greek_extended_training.png')
    plt.show() 
    # save model 
    torch.save(model.state_dict(), 'greek_extended_model.pth')
    print(f'\nModel saved (supports {num_classes} classes: {class_names})') 
    # test on custom images 
    if len(argv) > 1 and os.path.isdir(argv[1]):
        print(f'\n=== Testing custom images from {argv[1]} ===')
        test_custom(model, device, argv[1], dataset_classes) 
    return 
if __name__ == "__main__":
    main(sys.argv) 