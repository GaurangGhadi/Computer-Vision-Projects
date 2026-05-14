# Gaurang Ghadi  
# CS 5330 Project 5
# April 2026 
# Project 5 Extension different CV task: CIFAR-10 classification 
import sys
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
import torchvision
import matplotlib.pyplot as plt
import numpy as np 
# CNN for CIFAR-10 (3ch 32x32 images instead of 1ch 28x28)
class CifarNetwork(nn.Module):
    # same idea as MNIST network but adapted for color images
    def __init__(self):
        super().__init__()
        self.conv1 = nn.Conv2d(3, 16, kernel_size=5, padding=2)
        self.conv2 = nn.Conv2d(16, 32, kernel_size=5, padding=2)
        self.conv2_drop = nn.Dropout2d(p=0.25)
        # 32x32 -> pool -> 16x16 -> pool -> 8x8, so 32*8*8 = 2048
        self.fc1 = nn.Linear(2048, 128)
        self.fc2 = nn.Linear(128, 10) 
    # computes a forward pass for the network
    def forward(self, x):
        x = F.relu(F.max_pool2d(self.conv1(x), 2))
        x = F.relu(F.max_pool2d(self.conv2_drop(self.conv2(x)), 2))
        x = x.view(x.size(0), -1)
        x = F.relu(self.fc1(x))
        x = F.dropout(x, p=0.5, training=self.training)
        x = self.fc2(x)
        return F.log_softmax(x, dim=1) 
# class names for cifar-10
CIFAR_CLASSES = ['airplane', 'automobile', 'bird', 'cat', 'deer',
                 'dog', 'frog', 'horse', 'ship', 'truck'] 
# trains for one epoch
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
# evaluates on test set
def test_model(model, device, loader):
    model.eval()
    total_loss = 0
    correct = 0
    with torch.no_grad():
        for data, target in loader:
            data, target = data.to(device), target.to(device)
            output = model(data)
            total_loss += F.nll_loss(output, target, reduction='sum').item()
            pred = output.argmax(dim=1)
            correct += pred.eq(target).sum().item()
    n = len(loader.dataset)
    return total_loss / n, 100. * correct / n 
# plots example images from the dataset
def show_examples(loader, n=12):
    batch = next(iter(loader))
    data, targets = batch
    fig, axes = plt.subplots(2, 6, figsize=(12, 4))
    for i in range(n):
        ax = axes[i // 6][i % 6]
        img = data[i].permute(1, 2, 0).numpy()
        # undo normalization for display
        img = img * np.array([0.247, 0.243, 0.261]) + np.array([0.491, 0.482, 0.446])
        img = np.clip(img, 0, 1)
        ax.imshow(img)
        ax.set_title(CIFAR_CLASSES[targets[i].item()], fontsize=8)
        ax.set_xticks([])
        ax.set_yticks([])
    plt.suptitle('CIFAR-10 Examples')
    plt.tight_layout()
    plt.savefig('cifar10_examples.png')
    plt.show() 
# main function
def main(argv): 
    torch.manual_seed(42)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu") 
    # cifar-10 with standard normalization
    transform_train = torchvision.transforms.Compose([
        torchvision.transforms.RandomHorizontalFlip(),
        torchvision.transforms.ToTensor(),
        torchvision.transforms.Normalize((0.491, 0.482, 0.446), (0.247, 0.243, 0.261))
    ])
    transform_test = torchvision.transforms.Compose([
        torchvision.transforms.ToTensor(),
        torchvision.transforms.Normalize((0.491, 0.482, 0.446), (0.247, 0.243, 0.261))
    ]) 
    train_set = torchvision.datasets.CIFAR10('data', train=True, download=True, transform=transform_train)
    test_set = torchvision.datasets.CIFAR10('data', train=False, download=True, transform=transform_test)
    train_loader = torch.utils.data.DataLoader(train_set, batch_size=64, shuffle=True)
    test_loader = torch.utils.data.DataLoader(test_set, batch_size=1000, shuffle=False) 
    show_examples(test_loader) 
    # create and train model
    model = CifarNetwork().to(device)
    print('CIFAR-10 Model:')
    print(model)
    print(f'Total params: {sum(p.numel() for p in model.parameters()):,}') 
    optimizer = optim.Adam(model.parameters(), lr=0.001) 
    n_epochs = 15
    train_losses, test_losses = [], []
    train_accs, test_accs = [], [] 
    for epoch in range(1, n_epochs + 1):
        tr_loss, tr_acc = train_epoch(model, device, train_loader, optimizer)
        te_loss, te_acc = test_model(model, device, test_loader)
        train_losses.append(tr_loss)
        test_losses.append(te_loss)
        train_accs.append(tr_acc)
        test_accs.append(te_acc)
        print(f'Epoch {epoch}: train_acc={tr_acc:.1f}% test_acc={te_acc:.1f}%') 
    # plot results
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4)) 
    ax1.plot(range(1, n_epochs + 1), train_losses, 'o-', color='teal', label='Train')
    ax1.plot(range(1, n_epochs + 1), test_losses, 'o-', color='coral', label='Test')
    ax1.set_xlabel('Epoch')
    ax1.set_ylabel('Loss')
    ax1.set_title('CIFAR-10 Training')
    ax1.legend() 
    ax2.plot(range(1, n_epochs + 1), train_accs, 'o-', color='teal', label='Train')
    ax2.plot(range(1, n_epochs + 1), test_accs, 'o-', color='coral', label='Test')
    ax2.set_xlabel('Epoch')
    ax2.set_ylabel('Accuracy (%)')
    ax2.set_title('CIFAR-10 Accuracy')
    ax2.legend() 
    plt.tight_layout()
    plt.savefig('cifar10_results.png')
    plt.show() 
    # show predictions on test examples
    model.eval()
    batch = next(iter(test_loader))
    data, targets = batch
    with torch.no_grad():
        preds = model(data[:9].to(device)).argmax(dim=1).cpu() 
    fig, axes = plt.subplots(3, 3, figsize=(7, 7))
    for i in range(9):
        ax = axes[i // 3][i % 3]
        img = data[i].permute(1, 2, 0).numpy()
        img = img * np.array([0.247, 0.243, 0.261]) + np.array([0.491, 0.482, 0.446])
        img = np.clip(img, 0, 1)
        ax.imshow(img)
        correct = preds[i].item() == targets[i].item()
        color = 'green' if correct else 'red'
        ax.set_title(f'{CIFAR_CLASSES[preds[i]]}', color=color, fontsize=9)
        ax.set_xticks([])
        ax.set_yticks([])
    plt.suptitle('CIFAR-10 Predictions (green=correct, red=wrong)')
    plt.tight_layout()
    plt.savefig('cifar10_predictions.png')
    plt.show() 
    print(f'\nFinal test accuracy: {test_accs[-1]:.2f}%')
    print('cifar is way harder than mnist so ~65% is normal for this simple architecture') 
    return 
if __name__ == "__main__":
    main(sys.argv) 