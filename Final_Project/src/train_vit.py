# Gaurang Ghadi
# CS 5330 Final Project
# April 2026 
# Final Project: Vision Transformer on GTSRB 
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
# config class for transformer hyperparams 
class NetConfig: 
    def __init__(self,
                 name = 'vit_gtsrb',
                 dataset = 'gtsrb',
                 patch_size = 4,
                 stride = 4,
                 embed_dim = 128,
                 depth = 6,
                 num_heads = 8,
                 mlp_dim = 256,
                 dropout = 0.1,
                 use_cls_token = True,
                 epochs = 100,
                 batch_size = 128,
                 lr = 3e-4,
                 weight_decay = 1e-4,
                 seed = 42,
                 device = 'cpu',
                 ): 
        # GTSRB dataset attributes 
        self.image_size = 32
        self.in_channels = 3
        self.num_classes = 43 
        self.name = name
        self.dataset = dataset
        self.patch_size = patch_size
        self.stride = stride
        self.embed_dim = embed_dim
        self.depth = depth
        self.num_heads = num_heads
        self.mlp_dim = mlp_dim
        self.dropout = dropout
        self.use_cls_token = use_cls_token
        self.epochs = epochs
        self.batch_size = batch_size
        self.lr = lr
        self.weight_decay = weight_decay
        self.seed = seed
        self.device = device 
# patch embedding  
class PatchEmbedding(nn.Module): 
    def __init__(self, image_size, patch_size, stride, in_channels, embed_dim):
        super().__init__()
        self.image_size = image_size
        self.patch_size = patch_size
        self.stride = stride
        self.in_channels = in_channels
        self.embed_dim = embed_dim 
        self.unfold = nn.Unfold(kernel_size=patch_size, stride=stride)
        self.patch_dim = in_channels * patch_size * patch_size
        self.proj = nn.Linear(self.patch_dim, self.embed_dim)
        self.num_patches = self._compute_num_patches() 
    def _compute_num_patches(self):
        positions_per_dim = ((self.image_size - self.patch_size) // self.stride) + 1
        return positions_per_dim * positions_per_dim 
    def forward(self, x):
        x = self.unfold(x)
        x = x.transpose(1, 2)
        x = self.proj(x)
        return x 
# vision transformer for GTSRB 
class NetTransformer(nn.Module): 
    def __init__(self, config):
        super(NetTransformer, self).__init__() 
        self.patch_embed = PatchEmbedding(
            image_size=config.image_size,
            patch_size=config.patch_size,
            stride=config.stride,
            in_channels=config.in_channels,
            embed_dim=config.embed_dim,
        ) 
        num_tokens = self.patch_embed.num_patches
        print("Number of tokens: %d" % (num_tokens)) 
        self.use_cls_token = config.use_cls_token 
        if self.use_cls_token:
            self.cls_token = nn.Parameter(torch.zeros(1, 1, config.embed_dim))
            total_tokens = num_tokens + 1
        else:
            self.cls_token = None
            total_tokens = num_tokens 
        self.pos_embed = nn.Parameter(torch.zeros(1, total_tokens, config.embed_dim))
        self.pos_dropout = nn.Dropout(config.dropout) 
        nn.init.trunc_normal_(self.pos_embed, std=0.02)
        if self.cls_token is not None:
            nn.init.trunc_normal_(self.cls_token, std=0.02) 
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=config.embed_dim,
            nhead=config.num_heads,
            dim_feedforward=config.mlp_dim,
            dropout=config.dropout,
            activation='gelu',
            batch_first=True,
            norm_first=True,
        ) 
        self.encoder = nn.TransformerEncoder(
            encoder_layer=encoder_layer,
            num_layers=config.depth,
        ) 
        self.norm = nn.LayerNorm(config.embed_dim) 
        self.classifier = nn.Sequential(
            nn.Linear(config.embed_dim, config.mlp_dim),
            nn.GELU(),
            nn.Dropout(config.dropout),
            nn.Linear(config.mlp_dim, config.num_classes)
        ) 
    # forward pass 
    def forward(self, x):
        x = self.patch_embed(x)
        batch_size = x.size(0) 
        if self.use_cls_token:
            cls_token = self.cls_token.expand(batch_size, -1, -1)
            x = torch.cat([cls_token, x], dim=1) 
        x = x + self.pos_embed
        x = self.pos_dropout(x)
        x = self.encoder(x) 
        if self.use_cls_token:
            x = x[:, 0]
        else:
            x = x.mean(dim=1) 
        x = self.norm(x)
        x = self.classifier(x)
        return F.log_softmax(x, dim=1) 
# train one epoch 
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
# evaluate the model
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
# main function 
def main(argv): 
    config = NetConfig()
    torch.manual_seed(config.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu") 
    transform = torchvision.transforms.Compose([
        torchvision.transforms.Resize((32, 32)),
        torchvision.transforms.ToTensor(),
        torchvision.transforms.Normalize((0.485, 0.456, 0.406), (0.229, 0.224, 0.225))
    ]) 
    train_set = torchvision.datasets.GTSRB('data', split='train', download=True, transform=transform)
    test_set = torchvision.datasets.GTSRB('data', split='test', download=True, transform=transform)
    train_loader = torch.utils.data.DataLoader(train_set, batch_size=config.batch_size, shuffle=True)
    test_loader = torch.utils.data.DataLoader(test_set, batch_size=config.batch_size, shuffle=False) 
    print(f'Train set: {len(train_set)}, Test set: {len(test_set)}')
    model = NetTransformer(config).to(device) 
    print('Transformer Model:')
    print(model)
    print(f'\nTotal params: {sum(p.numel() for p in model.parameters()):,}') 
    optimizer = optim.AdamW(model.parameters(), lr=config.lr, weight_decay=config.weight_decay)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=config.epochs) 
    train_losses, test_losses = [], []
    train_accs, test_accs = [], []
    start_time = time.time() 
    for epoch in range(1, config.epochs + 1):
        tr_loss, tr_acc = train_epoch(model, device, train_loader, optimizer)
        te_loss, te_acc = test_model(model, device, test_loader)
        scheduler.step()
        train_losses.append(tr_loss)
        test_losses.append(te_loss)
        train_accs.append(tr_acc)
        test_accs.append(te_acc)
        print(f'Epoch {epoch}: train_loss={tr_loss:.4f} train_acc={tr_acc:.2f}% '
              f'test_loss={te_loss:.4f} test_acc={te_acc:.2f}%')
    elapsed = time.time() - start_time
    print(f'\nTotal training time: {elapsed:.1f}s ({elapsed/60:.1f} min)') 
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4))
    epochs_range = list(range(1, config.epochs + 1)) 
    ax1.plot(epochs_range, train_losses, 'o-', color='steelblue', label='Train')
    ax1.plot(epochs_range, test_losses, 'o-', color='coral', label='Test')
    ax1.set_xlabel('Epoch')
    ax1.set_ylabel('Loss')
    ax1.set_title('ViT - Loss')
    ax1.legend() 
    ax2.plot(epochs_range, train_accs, 'o-', color='steelblue', label='Train')
    ax2.plot(epochs_range, test_accs, 'o-', color='coral', label='Test')
    ax2.set_xlabel('Epoch')
    ax2.set_ylabel('Accuracy (%)')
    ax2.set_title('ViT - Accuracy')
    ax2.legend() 
    plt.tight_layout()
    plt.savefig('gtsrb_vit_training.png')
    plt.show() 
    torch.save(model.state_dict(), 'gtsrb_vit_model.pth')
    with open('gtsrb_vit_time.txt', 'w') as f:
        f.write(f'{elapsed:.2f}')
    print(f'\nFinal test accuracy: {test_accs[-1]:.2f}%')
    print('Model saved to gtsrb_vit_model.pth') 
    return 
if __name__ == "__main__":
    main(sys.argv)


