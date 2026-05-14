# Gaurang Ghadi
# CS 5330 Project 5
# April 2026 
# Project 5: train and save MNIST digit recognition network 
import sys
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
import torchvision
import matplotlib.pyplot as plt 
class MyNetwork(nn.Module):
    # build the network structure 
    def __init__(self):
        super(MyNetwork, self).__init__()
        self.conv1 = nn.Conv2d(1, 10, kernel_size=5)
        self.conv2 = nn.Conv2d(10, 20, kernel_size=5)
        self.conv2_drop = nn.Dropout2d(p=0.5)
        self.fc1 = nn.Linear(320, 50)
        self.fc2 = nn.Linear(50, 10) 
    # compute a forward pass for the network 
    def forward(self, x):
        x = F.relu(F.max_pool2d(self.conv1(x), 2))
        x = F.relu(F.max_pool2d(self.conv2_drop(self.conv2(x)), 2))
        x = x.view(-1, 320)  # 20 * 4 * 4
        x = F.relu(self.fc1(x))
        x = self.fc2(x)
        return F.log_softmax(x, dim=1) 
# train the network for one epoch 
def train_network(model, device, train_loader, optimizer, epoch, train_losses, train_counter, log_interval=100):
    model.train()
    for batch_idx, (data, target) in enumerate(train_loader):
        data, target = data.to(device), target.to(device)
        optimizer.zero_grad()
        output = model(data)
        loss = F.nll_loss(output, target)
        loss.backward()
        optimizer.step()
        if batch_idx % log_interval == 0:
            print(f'Epoch {epoch} [{batch_idx * len(data)}/{len(train_loader.dataset)} '
                  f'({100. * batch_idx / len(train_loader):.0f}%)]\tLoss: {loss.item():.6f}')
            train_losses.append(loss.item())
            train_counter.append((batch_idx * len(data)) + ((epoch - 1) * len(train_loader.dataset))) 
# tests network, returns loss + acc
def test_network(model, device, test_loader, test_losses):
    model.eval()
    test_loss = 0
    correct = 0
    with torch.no_grad():
        for data, target in test_loader:
            data, target = data.to(device), target.to(device)
            output = model(data)
            test_loss += F.nll_loss(output, target, reduction='sum').item()
            pred = output.argmax(dim=1, keepdim=True)
            correct += pred.eq(target.view_as(pred)).sum().item()
    test_loss /= len(test_loader.dataset)
    test_losses.append(test_loss)
    acc = 100. * correct / len(test_loader.dataset)
    print(f'\nTest set: Avg loss: {test_loss:.4f}, Accuracy: {correct}/{len(test_loader.dataset)} ({acc:.2f}%)\n')
    return test_loss, acc 
# plots the first 6 examples from test set
def plot_first_six(test_loader):
    examples = enumerate(test_loader)
    batch_idx, (data, targets) = next(examples)
    fig, axes = plt.subplots(2, 3, figsize=(8, 5))
    for i in range(6):
        ax = axes[i // 3][i % 3]
        ax.imshow(data[i][0], cmap='gray')
        ax.set_title(f'Label: {targets[i].item()}')
        ax.set_xticks([])
        ax.set_yticks([])
    plt.tight_layout()
    plt.savefig('first_six.png')
    plt.show() 
# main function 
def main(argv): 
    # set random seed for reproducibility 
    torch.manual_seed(42) 
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu") 
    n_epochs = 5
    batch_size = 64
    lr = 0.01
    momentum = 0.5 
    # load mnist data
    transform = torchvision.transforms.Compose([
        torchvision.transforms.ToTensor(),
        torchvision.transforms.Normalize((0.1307,), (0.3081,))
    ]) 
    train_set = torchvision.datasets.MNIST('data', train=True, download=True, transform=transform)
    test_set = torchvision.datasets.MNIST('data', train=False, download=True, transform=transform) 
    train_loader = torch.utils.data.DataLoader(train_set, batch_size=batch_size, shuffle=True)
    test_loader = torch.utils.data.DataLoader(test_set, batch_size=1000, shuffle=False) 
    # plot 
    plot_first_six(test_loader) 
    # create model and optimizer 
    model = MyNetwork().to(device)
    optimizer = optim.SGD(model.parameters(), lr=lr, momentum=momentum) 
    # training loop
    train_losses = []
    train_counter = []
    test_losses = []
    train_accs = []
    test_accs = []  
    loss0, acc0 = test_network(model, device, test_loader, test_losses)
    test_accs.append(acc0) 
    for epoch in range(1, n_epochs + 1):
        train_network(model, device, train_loader, optimizer, epoch, train_losses, train_counter) 
        model.eval()
        correct = 0
        with torch.no_grad():
            for data, target in train_loader:
                data, target = data.to(device), target.to(device)
                pred = model(data).argmax(dim=1, keepdim=True)
                correct += pred.eq(target.view_as(pred)).sum().item()
        train_acc = 100. * correct / len(train_loader.dataset)
        train_accs.append(train_acc) 
        # test accuracy 
        _, test_acc = test_network(model, device, test_loader, test_losses)
        test_accs.append(test_acc) 
    # plot 
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4)) 
    # test loss 
    test_counter = [i * len(train_loader.dataset) for i in range(n_epochs + 1)] 
    ax1.plot(train_counter, train_losses, color='orange', label='Train loss')
    ax1.scatter(test_counter, test_losses, color='green', zorder=5, label='Test loss')
    ax1.set_xlabel('number of training examples seen')
    ax1.set_ylabel('negative log likelihood loss')
    ax1.legend() 
    epochs_range = list(range(1, n_epochs + 1))
    ax2.plot(epochs_range, train_accs, color='purple', marker='o', label='Train Accuracy')
    ax2.plot(epochs_range, test_accs[1:], color='darkcyan', marker='o', label='Test Accuracy')
    ax2.set_xlabel('Epoch')
    ax2.set_ylabel('Accuracy (%)')
    ax2.set_title('Training vs Test Accuracy')
    ax2.legend() 
    plt.tight_layout()
    plt.savefig('training_plot.png')
    plt.show() 
    # save the model 
    torch.save(model.state_dict(), 'mnist_model.pth')
    print('Model saved to mnist_model.pth') 
    return 
if __name__ == "__main__":
    main(sys.argv) 

     