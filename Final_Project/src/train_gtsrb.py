# Gaurang Ghadi
# CS 5330 Final Project
# April 2026 
# Final Project: train custom CNN on GTSRB traffic sign dataset 
import sys
import time
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
import torchvision
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt 
# GTSRB has 43 classes 
class CustomCNN(nn.Module):
    # 3 conv blocks with batchnorm 
    def __init__(self):
        super(CustomCNN, self).__init__() 
        self.conv1a = nn.Conv2d(3, 32, kernel_size=3, padding=1)
        self.bn1a = nn.BatchNorm2d(32)
        self.conv1b = nn.Conv2d(32, 32, kernel_size=3, padding=1)
        self.bn1b = nn.BatchNorm2d(32) 
        self.conv2a = nn.Conv2d(32, 64, kernel_size=3, padding=1)
        self.bn2a = nn.BatchNorm2d(64)
        self.conv2b = nn.Conv2d(64, 64, kernel_size=3, padding=1)
        self.bn2b = nn.BatchNorm2d(64) 
        self.conv3a = nn.Conv2d(64, 128, kernel_size=3, padding=1)
        self.bn3a = nn.BatchNorm2d(128)
        self.conv3b = nn.Conv2d(128, 128, kernel_size=3, padding=1)
        self.bn3b = nn.BatchNorm2d(128) 
        self.dropout = nn.Dropout(p=0.3)
        self.fc1 = nn.Linear(128, 128)
        self.fc2 = nn.Linear(128, 43) 
    # computes a forward pass for the network 
    def forward(self, x): 
        x = F.relu(self.bn1a(self.conv1a(x)))
        x = F.relu(self.bn1b(self.conv1b(x)))
        x = F.max_pool2d(x, 2) 
        x = F.relu(self.bn2a(self.conv2a(x)))
        x = F.relu(self.bn2b(self.conv2b(x)))
        x = F.max_pool2d(x, 2) 
        x = F.relu(self.bn3a(self.conv3a(x)))
        x = F.relu(self.bn3b(self.conv3b(x)))
        x = F.max_pool2d(x, 2) 
        x = F.adaptive_avg_pool2d(x, 1)
        x = x.view(x.size(0), -1)
        x = self.dropout(x)
        x = F.relu(self.fc1(x))
        x = self.dropout(x)
        x = self.fc2(x)
        return F.log_softmax(x, dim=1) 
# trains the network for one epoch
def train_epoch(model, device, loader, optimizer, epoch):
    model.train()
    total_loss = 0
    correct = 0
    for batch_idx, (data, target) in enumerate(loader):
        data, target = data.to(device), target.to(device)
        optimizer.zero_grad()
        output = model(data)
        loss = F.nll_loss(output, target)
        loss.backward()
        optimizer.step()
        total_loss += loss.item() * len(data)
        pred = output.argmax(dim=1)
        correct += pred.eq(target).sum().item()
        if batch_idx % 50 == 0:
            print(f'Epoch {epoch} [{batch_idx * len(data)}/{len(loader.dataset)}]\tLoss: {loss.item():.4f}')
    n = len(loader.dataset)
    return total_loss / n, 100. * correct / n 
# test the network, returns loss and accuracy
def test_network(model, device, loader):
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
# plot test examples with their class labels 
def plot_first_nine(test_loader):
    examples = enumerate(test_loader)
    batch_idx, (data, targets) = next(examples)
    fig, axes = plt.subplots(3, 3, figsize=(8, 8))
    for i in range(9):
        ax = axes[i // 3][i % 3]
        img = data[i].permute(1, 2, 0).numpy() 
        img = img * 0.229 + 0.485 
        import numpy as np
        img = np.clip(img, 0, 1)
        ax.imshow(img)
        ax.set_title(f'Class: {targets[i].item()}', fontsize=9)
        ax.set_xticks([])
        ax.set_yticks([])
    plt.suptitle('GTSRB First 9 Test Examples')
    plt.tight_layout()
    plt.savefig('gtsrb_first_nine.png')
    plt.show() 
# main function 
def main(argv): 
    torch.manual_seed(42)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu") 
    n_epochs = 20
    batch_size = 128
    lr = 0.001 
    transform_train = torchvision.transforms.Compose([
        torchvision.transforms.Resize((32, 32)),
        torchvision.transforms.ToTensor(),
        torchvision.transforms.Normalize((0.485, 0.456, 0.406), (0.229, 0.224, 0.225))
    ])
    transform_test = torchvision.transforms.Compose([
        torchvision.transforms.Resize((32, 32)),
        torchvision.transforms.ToTensor(),
        torchvision.transforms.Normalize((0.485, 0.456, 0.406), (0.229, 0.224, 0.225))
    ]) 
    train_set = torchvision.datasets.GTSRB('data', split='train', download=True, transform=transform_train)
    test_set = torchvision.datasets.GTSRB('data', split='test', download=True, transform=transform_test)
    train_loader = torch.utils.data.DataLoader(train_set, batch_size=batch_size, shuffle=True)
    test_loader = torch.utils.data.DataLoader(test_set, batch_size=batch_size, shuffle=False) 
    print(f'Train set: {len(train_set)}, Test set: {len(test_set)}')
    plot_first_nine(test_loader) 
    model = CustomCNN().to(device)
    print('Custom CNN Model:')
    print(model)
    print(f'Total params: {sum(p.numel() for p in model.parameters()):,}') 
    optimizer = optim.Adam(model.parameters(), lr=lr, weight_decay=1e-4) 
    # training loop 
    train_losses, test_losses = [], []
    train_accs, test_accs = [], []
    start_time = time.time() 
    for epoch in range(1, n_epochs + 1):
        tr_loss, tr_acc = train_epoch(model, device, train_loader, optimizer, epoch)
        te_loss, te_acc = test_network(model, device, test_loader)
        train_losses.append(tr_loss)
        test_losses.append(te_loss)
        train_accs.append(tr_acc)
        test_accs.append(te_acc)
        print(f'Epoch {epoch}: train_acc={tr_acc:.2f}% test_acc={te_acc:.2f}%')
    elapsed = time.time() - start_time
    print(f'\nTotal training time: {elapsed:.1f}s ({elapsed/60:.1f} min)') 
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4))
    epochs_range = list(range(1, n_epochs + 1)) 
    ax1.plot(epochs_range, train_losses, 'o-', color='orange', label='Train')
    ax1.plot(epochs_range, test_losses, 'o-', color='green', label='Test')
    ax1.set_xlabel('Epoch')
    ax1.set_ylabel('Loss')
    ax1.set_title('Custom CNN - Loss')
    ax1.legend() 
    ax2.plot(epochs_range, train_accs, 'o-', color='purple', label='Train')
    ax2.plot(epochs_range, test_accs, 'o-', color='darkcyan', label='Test')
    ax2.set_xlabel('Epoch')
    ax2.set_ylabel('Accuracy (%)')
    ax2.set_title('Custom CNN - Accuracy')
    ax2.legend() 
    plt.tight_layout()
    plt.savefig('gtsrb_cnn_training.png')
    plt.show() 
    # save the model 
    torch.save(model.state_dict(), 'gtsrb_cnn_model.pth') 
    with open('gtsrb_cnn_time.txt', 'w') as f:
        f.write(f'{elapsed:.2f}')
    print(f'\nFinal test accuracy: {test_accs[-1]:.2f}%')
    print('Model saved to gtsrb_cnn_model.pth') 
    return 
if __name__ == "__main__":
    main(sys.argv) 
