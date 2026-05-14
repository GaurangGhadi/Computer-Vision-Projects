# Gaurang Ghadi
# CS 5330 Project 5
# April 2026 
# Project 5 Extension: replace conv1 with Gabor filters and retrain 
import sys
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
import torchvision
import matplotlib.pyplot as plt
import numpy as np
from train_mnist import MyNetwork 
# make a single gabor filter 
def make_gabor(size, theta, frequency, sigma=2.0):
    x = np.arange(size) - size // 2
    y = np.arange(size) - size // 2
    X, Y = np.meshgrid(x, y)
    Xr = X * np.cos(theta) + Y * np.sin(theta)
    Yr = -X * np.sin(theta) + Y * np.cos(theta)
    gabor = np.exp(-(Xr**2 + Yr**2) / (2 * sigma**2)) * np.cos(2 * np.pi * frequency * Xr)
    return gabor.astype(np.float32) 
# makes 10 gabor filters: 5 orientations x 2 frequencies 
def make_gabor_bank(size=5):
    filters = []
    # 5 orientations x 2 frequencies = 10 filters
    for freq in [0.3, 0.5]:
        for angle in [0, 36, 72, 108, 144]:
            theta = np.radians(angle)
            g = make_gabor(size, theta, freq)
            # normalize to zero mean unit variance
            g = (g - g.mean()) / (g.std() + 1e-8)
            filters.append(g)
    return np.array(filters) 
# train model for one epoch 
def train_epoch(model, device, loader, optimizer):
    model.train()
    total_loss = 0
    correct = 0
    for data, target in loader:
        data, target = data.to(device), target.to(device)
        optimizer.zero_grad()
        output = model(data)
        loss = F.nll_loss(output, target)
        loss.backward()
        optimizer.step()
        total_loss += loss.item() * len(data)
        pred = output.argmax(dim=1)
        correct += pred.eq(target).sum().item()
    n = len(loader.dataset)
    return total_loss / n, 100. * correct / n 
# evaluate model on a dataset 
def test_model(model, device, loader):
    model.eval()
    correct = 0
    with torch.no_grad():
        for data, target in loader:
            data, target = data.to(device), target.to(device)
            pred = model(data).argmax(dim=1)
            correct += pred.eq(target).sum().item()
    return 100. * correct / len(loader.dataset) 
# main function
def main(argv): 
    torch.manual_seed(42)
    device = torch.device("cpu") 
    transform = torchvision.transforms.Compose([
        torchvision.transforms.ToTensor(),
        torchvision.transforms.Normalize((0.1307,), (0.3081,))
    ])
    train_set = torchvision.datasets.MNIST('data', train=True, download=True, transform=transform)
    test_set = torchvision.datasets.MNIST('data', train=False, download=True, transform=transform)
    train_loader = torch.utils.data.DataLoader(train_set, batch_size=64, shuffle=True)
    test_loader = torch.utils.data.DataLoader(test_set, batch_size=1000, shuffle=False) 
    # first test the original trained model for comparison
    original = MyNetwork().to(device)
    original.load_state_dict(torch.load('mnist_model.pth', map_location=device))
    original.eval()
    orig_acc = test_model(original, device, test_loader)
    print(f'Original model test accuracy: {orig_acc:.2f}%') 
    # create gabor filter bank
    gabor_bank = make_gabor_bank(size=5)
    print(f'\nGabor filter bank shape: {gabor_bank.shape}') 
    fig, axes = plt.subplots(2, 5, figsize=(12, 5))
    for i in range(10):
        r, c = i // 5, i % 5
        axes[r][c].imshow(gabor_bank[i])
        axes[r][c].set_title(f'Gabor {i}')
        axes[r][c].set_xticks([])
        axes[r][c].set_yticks([])
    plt.suptitle('Gabor Filter Bank (5x5)')
    plt.tight_layout()
    plt.savefig('gabor_filters.png')
    plt.show() 
    # create new model and replace conv1 with gabor filters
    model = MyNetwork().to(device) 
    gabor_tensor = torch.tensor(gabor_bank).unsqueeze(1)  # shape: [10, 1, 5, 5]
    model.conv1.weight = nn.Parameter(gabor_tensor)
    model.conv1.bias = nn.Parameter(torch.zeros(10)) 
    model.conv1.weight.requires_grad = False
    model.conv1.bias.requires_grad = False 
    print('\nModel with Gabor conv1 (frozen):')
    print(model) 
    trainable = [p for p in model.parameters() if p.requires_grad]
    optimizer = optim.SGD(trainable, lr=0.01, momentum=0.5) 
    # train
    n_epochs = 5
    train_accs = []
    test_accs = []
    losses = [] 
    for epoch in range(1, n_epochs + 1):
        loss, tr_acc = train_epoch(model, device, train_loader, optimizer)
        te_acc = test_model(model, device, test_loader)
        losses.append(loss)
        train_accs.append(tr_acc)
        test_accs.append(te_acc)
        print(f'Epoch {epoch}: loss={loss:.4f} train_acc={tr_acc:.1f}% test_acc={te_acc:.1f}%') 
    # plot comparison 
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4)) 
    ax1.plot(range(1, n_epochs + 1), losses, 'o-', color='purple')
    ax1.set_xlabel('Epoch')
    ax1.set_ylabel('Loss')
    ax1.set_title('Gabor Model - Training Loss') 
    ax2.plot(range(1, n_epochs + 1), train_accs, 'o-', color='teal', label='Train')
    ax2.plot(range(1, n_epochs + 1), test_accs, 'o-', color='coral', label='Test')
    ax2.axhline(y=orig_acc, color='gray', linestyle='--', label=f'Original ({orig_acc:.1f}%)')
    ax2.set_xlabel('Epoch')
    ax2.set_ylabel('Accuracy (%)')
    ax2.set_title('Gabor vs Original Model')
    ax2.legend() 
    plt.tight_layout()
    plt.savefig('gabor_results.png')
    plt.show() 
    print(f'\nFinal comparison:')
    print(f'  Original model: {orig_acc:.2f}%')
    print(f'  Gabor model:    {test_accs[-1]:.2f}%')
    diff = test_accs[-1] - orig_acc
    if diff > 0:
        print(f'  Gabor is {diff:.2f}% BETTER (surprising)')
    else:
        print(f'  Gabor is {-diff:.2f}% worse (expected since learned filters are optimized)') 
    return 
if __name__ == "__main__":
    main(sys.argv) 