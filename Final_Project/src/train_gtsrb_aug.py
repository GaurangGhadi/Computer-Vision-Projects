# Gaurang Ghadi
# CS 5330 Final Project
# April 2026 
# Final Project: train custom CNN with data augmentation 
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
from train_gtsrb import CustomCNN, train_epoch, test_network 
# main function 
def main(argv): 
    torch.manual_seed(42)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu") 
    n_epochs = 20
    batch_size = 128
    lr = 0.001 
    transform_train = torchvision.transforms.Compose([
        torchvision.transforms.Resize((36, 36)),
        torchvision.transforms.RandomCrop(32),
        torchvision.transforms.RandomAffine(degrees=10, translate=(0.1, 0.1)),
        torchvision.transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2),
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
    print('Using augmentation: random crop + affine + color jitter') 
    # create model 
    model = CustomCNN().to(device)
    print('Custom CNN Model (with aug):')
    print(f'Total params: {sum(p.numel() for p in model.parameters()):,}') 
    optimizer = optim.Adam(model.parameters(), lr=lr, weight_decay=1e-4) 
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
    ax1.set_title('Custom CNN + Aug - Loss')
    ax1.legend() 
    ax2.plot(epochs_range, train_accs, 'o-', color='purple', label='Train')
    ax2.plot(epochs_range, test_accs, 'o-', color='darkcyan', label='Test')
    ax2.set_xlabel('Epoch')
    ax2.set_ylabel('Accuracy (%)')
    ax2.set_title('Custom CNN + Aug - Accuracy')
    ax2.legend() 
    plt.tight_layout()
    plt.savefig('gtsrb_cnn_aug_training.png')
    plt.show() 
    torch.save(model.state_dict(), 'gtsrb_cnn_aug_model.pth')
    with open('gtsrb_cnn_aug_time.txt', 'w') as f:
        f.write(f'{elapsed:.2f}')
    print(f'\nFinal test accuracy: {test_accs[-1]:.2f}%')
    print('Model saved to gtsrb_cnn_aug_model.pth') 
    return 
if __name__ == "__main__":
    main(sys.argv)



