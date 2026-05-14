# Gaurang Ghadi
# CS 5330 Project 5
# April 2026 
# Project 5 Task 4: transformer based digit recognition using professor's template 
import sys
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
import torchvision
import matplotlib.pyplot as plt 
# config class for transformer hyperparams 
class NetConfig: 
    def __init__(self,
                 name = 'vit_base',
                 dataset = 'mnist',
                 patch_size = 4,
                 stride = 2,
                 embed_dim = 48,
                 depth = 4,
                 num_heads = 8,
                 mlp_dim = 128,
                 dropout = 0.1,
                 use_cls_token = False,
                 epochs = 15,
                 batch_size = 64,
                 lr = 1e-3,
                 weight_decay = 1e-4,
                 seed = 0,
                 optimizer = 'adamw',
                 device = 'cpu',
                 ): 
        # data set fixed attributes 
        self.image_size = 28
        self.in_channels = 1
        self.num_classes = 10 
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
        self.optimizer = optimizer
        self.device = device 
# patch embedding: splits image into patches and projects to tokens 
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
    # figure out how many patches we get from the image 
    def _compute_num_patches(self):
        positions_per_dim = ((self.image_size - self.patch_size) // self.stride) + 1
        return positions_per_dim * positions_per_dim 
    def forward(self, x):
        x = self.unfold(x)
        x = x.transpose(1, 2)
        x = self.proj(x)
        return x 
# transformer network for digit recognition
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
            nn.Linear(config.mlp_dim, config.num_classes)
        ) 
    # forward pass thru the transformer 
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
# train for one epoch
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
# test accuracy and loss 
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
    config = NetConfig(device='cpu')
    torch.manual_seed(config.seed)
    device = torch.device(config.device) 
    transform = torchvision.transforms.Compose([
        torchvision.transforms.ToTensor(),
        torchvision.transforms.Normalize((0.1307,), (0.3081,))
    ]) 
    train_set = torchvision.datasets.MNIST('data', train=True, download=True, transform=transform)
    test_set = torchvision.datasets.MNIST('data', train=False, download=True, transform=transform)
    train_loader = torch.utils.data.DataLoader(train_set, batch_size=config.batch_size, shuffle=True)
    test_loader = torch.utils.data.DataLoader(test_set, batch_size=1000, shuffle=False) 
    model = NetTransformer(config).to(device) 
    print('Transformer Model:')
    print(model)
    print(f'\nTotal params: {sum(p.numel() for p in model.parameters()):,}') 
    optimizer = optim.AdamW(model.parameters(), lr=config.lr, weight_decay=config.weight_decay) 
    train_losses, test_losses = [], []
    train_accs, test_accs = [], [] 
    for epoch in range(1, config.epochs + 1):
        tr_loss, tr_acc = train_epoch(model, device, train_loader, optimizer)
        te_loss, te_acc = test_model(model, device, test_loader)
        train_losses.append(tr_loss)
        test_losses.append(te_loss)
        train_accs.append(tr_acc)
        test_accs.append(te_acc)
        print(f'Epoch {epoch}: train_loss={tr_loss:.4f} train_acc={tr_acc:.1f}% '
              f'test_loss={te_loss:.4f} test_acc={te_acc:.1f}%') 
    # plot 
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4)) 
    ax1.plot(range(1, config.epochs + 1), train_losses, 'b-o', label='Train')
    ax1.plot(range(1, config.epochs + 1), test_losses, 'r-o', label='Test')
    ax1.set_xlabel('Epoch')
    ax1.set_ylabel('Loss')
    ax1.set_title('Transformer - Loss')
    ax1.legend() 
    ax2.plot(range(1, config.epochs + 1), train_accs, 'b-o', label='Train')
    ax2.plot(range(1, config.epochs + 1), test_accs, 'r-o', label='Test')
    ax2.set_xlabel('Epoch')
    ax2.set_ylabel('Accuracy (%)')
    ax2.set_title('Transformer - Accuracy')
    ax2.legend() 
    plt.tight_layout()
    plt.savefig('transformer_results.png')
    plt.show() 
    torch.save(model.state_dict(), 'transformer_model.pth')
    print(f'\nFinal test accuracy: {test_accs[-1]:.2f}%') 
    return 
if __name__ == "__main__":
    main(sys.argv) 