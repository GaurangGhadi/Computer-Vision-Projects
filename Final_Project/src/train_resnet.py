# Gaurang Ghadi
# CS 5330 Final Project
# April 2026 
# Final Project: ResNet18 transfer learning on GTSRB - 2 phase training 
import sys
import time
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
import torchvision
import torchvision.models as models
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt 
# pretrained ResNet18 
class ResNetGTSRB(nn.Module): 
    def __init__(self, num_classes=43):
        super(ResNetGTSRB, self).__init__() 
        self.backbone = models.resnet18(weights=models.ResNet18_Weights.IMAGENET1K_V1) 
        in_feats = self.backbone.fc.in_features
        self.backbone.fc = nn.Linear(in_feats, num_classes) 
    # forward pass 
    def forward(self, x):
        return F.log_softmax(self.backbone(x), dim=1) 
    # freeze backbone for phase 1 
    def freeze_backbone(self):
        for name, p in self.backbone.named_parameters():
            if not name.startswith('fc.'):
                p.requires_grad = False 
    # unfreeze everything for phase 2 
    def unfreeze_all(self):
        for p in self.backbone.parameters():
            p.requires_grad = True 
    def set_bn_eval(self):
        for m in self.backbone.modules():
            if isinstance(m, nn.BatchNorm2d):
                m.eval() 
# train one epoch 
def train_epoch(model, device, loader, optimizer, epoch, phase=''):
    model.train() 
    if hasattr(model, 'set_bn_eval'):
        model.set_bn_eval()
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
            print(f'[{phase}] Epoch {epoch} [{batch_idx * len(data)}/{len(loader.dataset)}]\tLoss: {loss.item():.4f}')
    n = len(loader.dataset)
    return total_loss / n, 100. * correct / n 
# test the model 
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
# main function 
def main(argv): 
    torch.manual_seed(42)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu") 
    batch_size = 128
    phase1_epochs = 5 
    phase2_epochs = 10 
    transform = torchvision.transforms.Compose([
        torchvision.transforms.Resize((96, 96)),
        torchvision.transforms.ToTensor(),
        torchvision.transforms.Normalize((0.485, 0.456, 0.406), (0.229, 0.224, 0.225))
    ]) 
    train_set = torchvision.datasets.GTSRB('data', split='train', download=True, transform=transform)
    test_set = torchvision.datasets.GTSRB('data', split='test', download=True, transform=transform)
    train_loader = torch.utils.data.DataLoader(train_set, batch_size=batch_size, shuffle=True)
    test_loader = torch.utils.data.DataLoader(test_set, batch_size=batch_size, shuffle=False) 
    print(f'Train set: {len(train_set)}, Test set: {len(test_set)}') 
    # create model 
    model = ResNetGTSRB(num_classes=43).to(device)
    print('ResNet18 Model (fc replaced with 43-class head):')
    print(model.backbone.fc)
    print(f'Total params: {sum(p.numel() for p in model.parameters()):,}') 
    train_losses, test_losses = [], []
    train_accs, test_accs = [], []
    start_time = time.time() 
    # PHASE 1: freeze backbone  
    print('\n=== Phase 1: Frozen backbone, training fc only ===')
    model.freeze_backbone() 
    model.set_bn_eval()
    trainable = [p for p in model.parameters() if p.requires_grad]
    print(f'Trainable params (phase 1): {sum(p.numel() for p in trainable):,}')
    optimizer = optim.Adam(trainable, lr=0.001, weight_decay=1e-4) 
    for epoch in range(1, phase1_epochs + 1):
        tr_loss, tr_acc = train_epoch(model, device, train_loader, optimizer, epoch, phase='P1')
        te_loss, te_acc = test_network(model, device, test_loader)
        train_losses.append(tr_loss)
        test_losses.append(te_loss)
        train_accs.append(tr_acc)
        test_accs.append(te_acc)
        print(f'P1 Epoch {epoch}: train_acc={tr_acc:.2f}% test_acc={te_acc:.2f}%') 
    # PHASE 2: unfreeze and fine-tune everything at lower LR 
    print('\n=== Phase 2: Unfrozen, fine-tuning all layers ===')
    model.unfreeze_all() 
    model.set_bn_eval()
    print(f'Trainable params (phase 2): {sum(p.numel() for p in model.parameters() if p.requires_grad):,}')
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
    ax1.axvline(x=phase1_epochs + 0.5, color='gray', linestyle='--', label='Phase boundary')
    ax1.set_xlabel('Epoch')
    ax1.set_ylabel('Loss')
    ax1.set_title('ResNet18 TL - Loss')
    ax1.legend() 
    ax2.plot(epochs_range, train_accs, 'o-', color='purple', label='Train')
    ax2.plot(epochs_range, test_accs, 'o-', color='darkcyan', label='Test')
    ax2.axvline(x=phase1_epochs + 0.5, color='gray', linestyle='--', label='Phase boundary')
    ax2.set_xlabel('Epoch')
    ax2.set_ylabel('Accuracy (%)')
    ax2.set_title('ResNet18 TL - Accuracy')
    ax2.legend() 
    plt.tight_layout()
    plt.savefig('gtsrb_resnet_training.png')
    plt.show() 
    torch.save(model.state_dict(), 'gtsrb_resnet_model.pth')
    with open('gtsrb_resnet_time.txt', 'w') as f:
        f.write(f'{elapsed:.2f}')
    print(f'\nFinal test accuracy: {test_accs[-1]:.2f}%')
    print('Model saved to gtsrb_resnet_model.pth') 
    return 
if __name__ == "__main__":
    main(sys.argv)



