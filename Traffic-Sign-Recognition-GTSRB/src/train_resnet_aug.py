# Gaurang Ghadi
# CS 5330 Final Project
# April 2026 
# Final Project: ResNet18 transfer learning with augmentation 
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
from train_resnet import ResNetGTSRB, train_epoch, test_network 
# main function 
def main(argv): 
    torch.manual_seed(42)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu") 
    batch_size = 128
    phase1_epochs = 5
    phase2_epochs = 10 
    # augmented training pipeline 
    transform_train = torchvision.transforms.Compose([
        torchvision.transforms.Resize((108, 108)),
        torchvision.transforms.RandomCrop(96),
        torchvision.transforms.RandomAffine(degrees=10, translate=(0.1, 0.1)),
        torchvision.transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2),
        torchvision.transforms.ToTensor(),
        torchvision.transforms.Normalize((0.485, 0.456, 0.406), (0.229, 0.224, 0.225))
    ])
    transform_test = torchvision.transforms.Compose([
        torchvision.transforms.Resize((96, 96)),
        torchvision.transforms.ToTensor(),
        torchvision.transforms.Normalize((0.485, 0.456, 0.406), (0.229, 0.224, 0.225))
    ]) 
    train_set = torchvision.datasets.GTSRB('data', split='train', download=True, transform=transform_train)
    test_set = torchvision.datasets.GTSRB('data', split='test', download=True, transform=transform_test)
    train_loader = torch.utils.data.DataLoader(train_set, batch_size=batch_size, shuffle=True)
    test_loader = torch.utils.data.DataLoader(test_set, batch_size=batch_size, shuffle=False) 
    print(f'Train set: {len(train_set)}, Test set: {len(test_set)}')
    print('Using augmentation: random crop + affine + color jitter') 
    model = ResNetGTSRB(num_classes=43).to(device)
    print(f'Total params: {sum(p.numel() for p in model.parameters()):,}') 
    train_losses, test_losses = [], []
    train_accs, test_accs = [], []
    start_time = time.time() 
    # phase 1 
    print('\n=== Phase 1: Frozen backbone ===')
    model.freeze_backbone()
    model.set_bn_eval()
    trainable = [p for p in model.parameters() if p.requires_grad]
    optimizer = optim.Adam(trainable, lr=0.001, weight_decay=1e-4) 
    for epoch in range(1, phase1_epochs + 1):
        tr_loss, tr_acc = train_epoch(model, device, train_loader, optimizer, epoch, phase='P1')
        te_loss, te_acc = test_network(model, device, test_loader)
        train_losses.append(tr_loss)
        test_losses.append(te_loss)
        train_accs.append(tr_acc)
        test_accs.append(te_acc)
        print(f'P1 Epoch {epoch}: train_acc={tr_acc:.2f}% test_acc={te_acc:.2f}%') 
    # phase 2
    print('\n=== Phase 2: Full fine-tune ===')
    model.unfreeze_all()
    model.set_bn_eval()
    optimizer = optim.Adam(
        filter(lambda p: p.requires_grad, model.parameters()),
        lr=0.0001, weight_decay=1e-4)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=phase2_epochs) 
    for epoch in range(1, phase2_epochs + 1):
        tr_loss, tr_acc = train_epoch(model, device, train_loader, optimizer, epoch, phase='P2')
        te_loss, te_acc = test_network(model, device, test_loader)
        scheduler.step()
        train_losses.append(tr_loss)
        test_losses.append(te_loss)
        train_accs.append(tr_acc)
        test_accs.append(te_acc)
        print(f'P2 Epoch {epoch}: train_acc={tr_acc:.2f}% test_acc={te_acc:.2f}%')
    elapsed = time.time() - start_time
    print(f'\nTotal training time: {elapsed:.1f}s ({elapsed/60:.1f} min)') 
    total_epochs = phase1_epochs + phase2_epochs
    epochs_range = list(range(1, total_epochs + 1))
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4)) 
    ax1.plot(epochs_range, train_losses, 'o-', color='orange', label='Train')
    ax1.plot(epochs_range, test_losses, 'o-', color='green', label='Test')
    ax1.axvline(x=phase1_epochs + 0.5, color='gray', linestyle='--')
    ax1.set_xlabel('Epoch')
    ax1.set_ylabel('Loss')
    ax1.set_title('ResNet18 TL + Aug - Loss')
    ax1.legend() 
    ax2.plot(epochs_range, train_accs, 'o-', color='purple', label='Train')
    ax2.plot(epochs_range, test_accs, 'o-', color='darkcyan', label='Test')
    ax2.axvline(x=phase1_epochs + 0.5, color='gray', linestyle='--')
    ax2.set_xlabel('Epoch')
    ax2.set_ylabel('Accuracy (%)')
    ax2.set_title('ResNet18 TL + Aug - Accuracy')
    ax2.legend() 
    plt.tight_layout()
    plt.savefig('gtsrb_resnet_aug_training.png')
    plt.show() 
    torch.save(model.state_dict(), 'gtsrb_resnet_aug_model.pth')
    with open('gtsrb_resnet_aug_time.txt', 'w') as f:
        f.write(f'{elapsed:.2f}')
    print(f'\nFinal test accuracy: {test_accs[-1]:.2f}%')
    print('Model saved to gtsrb_resnet_aug_model.pth') 
    return 
if __name__ == "__main__":
    main(sys.argv)





