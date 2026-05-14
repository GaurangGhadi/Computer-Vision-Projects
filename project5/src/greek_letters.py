# Gaurang Ghadi
# CS 5330 Project 5
# April 2026 
# Project 5 Task 3: transfer learning on greek letters (alpha, beta, gamma) 
# import statements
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
# custom transform to match greek letter images to mnist format
class GreekTransform:
    def __init__(self):
        pass 
    def __call__(self, x):
        x = torchvision.transforms.functional.rgb_to_grayscale(x)
        x = torchvision.transforms.functional.affine(x, 0, (0, 0), 36/128, 0)
        x = torchvision.transforms.functional.center_crop(x, (28, 28))
        return torchvision.transforms.functional.invert(x) 
# train one epoch on greek data
def train_greek(model, device, train_loader, optimizer, epoch):
    model.train()
    total_loss = 0
    correct = 0
    total = 0
    for data, target in train_loader:
        data, target = data.to(device), target.to(device)
        optimizer.zero_grad()
        output = model(data)
        loss = F.nll_loss(output, target)
        loss.backward()
        optimizer.step()
        total_loss += loss.item()
        pred = output.argmax(dim=1, keepdim=True)
        correct += pred.eq(target.view_as(pred)).sum().item()
        total += len(data) 
    avg_loss = total_loss / len(train_loader)
    acc = 100. * correct / total
    return avg_loss, acc 
# test on custom handwritten greek images
def test_custom_greek(model, device, img_dir):
    import cv2
    model.eval()
    transform = torchvision.transforms.Compose([
        torchvision.transforms.ToTensor(),
        GreekTransform(),
        torchvision.transforms.Normalize((0.1307,), (0.3081,))
    ]) 
    labels = ['alpha', 'beta', 'gamma']
    results = []
    files = sorted([f for f in os.listdir(img_dir) if f.endswith(('.png', '.jpg', '.jpeg'))]) 
    for fname in files:
        path = os.path.join(img_dir, fname)
        img = cv2.imread(path)
        if img is None:
            continue 
        # need RGB 
        img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        from PIL import Image
        pil_img = Image.fromarray(img_rgb) 
        img_tensor = transform(pil_img).unsqueeze(0).to(device) 
        with torch.no_grad():
            output = model(img_tensor)
        pred = output.argmax(dim=1).item()
        results.append((fname, img, labels[pred], pred))
        print(f'{fname}: predicted {labels[pred]}') 
    # plot 
    if results:
        n = len(results)
        cols = min(4, n)
        rows = (n + cols - 1) // cols
        fig, axes = plt.subplots(rows, cols, figsize=(3 * cols, 3.5 * rows))
        if n == 1:
            axes = np.array([[axes]])
        axes = np.atleast_2d(axes) 
        for i, (fname, img, label, _) in enumerate(results):
            axes[i // cols][i % cols].imshow(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
            axes[i // cols][i % cols].set_title(f'Pred: {label}')
            axes[i // cols][i % cols].set_xticks([])
            axes[i // cols][i % cols].set_yticks([]) 
        for i in range(n, rows * cols):
            axes[i // cols][i % cols].axis('off') 
        plt.tight_layout()
        plt.savefig('greek_custom_results.png')
        plt.show() 
# main function
def main(argv): 
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu") 
    # load pretrained mnist model
    model = MyNetwork().to(device)
    model.load_state_dict(torch.load('mnist_model.pth', map_location=device)) 
    for param in model.parameters():
        param.requires_grad = False 
    # replace last layer with 3 outputs (alpha, beta, gamma)
    model.fc2 = nn.Linear(50, 3) 
    model = model.to(device)
    print('Modified model:')
    print(model) 
    # set up greek data
    training_set_path = 'greek_train'  
    if not os.path.isdir(training_set_path):
        print('greek_train folder not found - download and extract the dataset first')
        return 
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
    optimizer = optim.SGD(model.fc2.parameters(), lr=0.01, momentum=0.5) 
    n_epochs = 100
    losses = []
    accs = [] 
    for epoch in range(1, n_epochs + 1):
        loss, acc = train_greek(model, device, greek_train, optimizer, epoch)
        losses.append(loss)
        accs.append(acc)
        if epoch % 10 == 0:
            print(f'Epoch {epoch}: loss={loss:.4f}, acc={acc:.1f}%') 
    # plot 
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 4))
    ax1.plot(range(1, n_epochs + 1), losses, 'b-')
    ax1.set_xlabel('Epoch')
    ax1.set_ylabel('Loss')
    ax1.set_title('Greek Letter Training Loss') 
    ax2.plot(range(1, n_epochs + 1), accs, 'r-')
    ax2.set_xlabel('Epoch')
    ax2.set_ylabel('Accuracy (%)')
    ax2.set_title('Greek Letter Training Accuracy') 
    plt.tight_layout()
    plt.savefig('greek_training.png')
    plt.show() 
    # save greek model 
    torch.save(model.state_dict(), 'greek_model.pth')
    print('Greek model saved') 
    # test on custom images  
    if len(argv) > 1 and os.path.isdir(argv[1]):
        print(f'\n=== Testing custom greek letters from {argv[1]} ===')
        test_custom_greek(model, device, argv[1]) 
    return 
if __name__ == "__main__":
    main(sys.argv) 

     