# Gaurang Ghadi
# CS 5330 Project 5
# April 2026 
# Project 5 Extension: enhanced transformer with conv patch embedding + attention pooling 
import sys
import math
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
import torchvision
import matplotlib.pyplot as plt
from transformer_mnist import NetConfig, NetTransformer, train_epoch, test_model 
# conv patch embedding: does extract+project in one conv2d op 
class ConvPatchEmbedding(nn.Module):
    # single conv layer replaces unfold+linear
    def __init__(self, image_size, patch_size, stride, in_channels, embed_dim):
        super().__init__()
        self.proj = nn.Conv2d(in_channels, embed_dim,
                              kernel_size=patch_size, stride=stride)
        positions = ((image_size - patch_size) // stride) + 1
        self.num_patches = positions * positions 
    # forward pass: conv then reshape to token sequence 
    def forward(self, x):
        x = self.proj(x)
        B, C, H, W = x.shape
        x = x.flatten(2).transpose(1, 2)
        return x 
# attention pooling: learns which tokens to focus on 
class AttentionPool(nn.Module): 
    def __init__(self, embed_dim):
        super().__init__()
        self.query = nn.Parameter(torch.randn(1, 1, embed_dim))
        self.scale = embed_dim ** -0.5 
    # computes attention-weighted sum of tokens 
    def forward(self, x):
        B = x.size(0)
        q = self.query.expand(B, -1, -1)
        attn = (q @ x.transpose(-2, -1)) * self.scale
        attn = F.softmax(attn, dim=-1)
        out = (attn @ x).squeeze(1)
        return out 
# enhanced transformer with conv embedding + attention pooling + deeper classifier
class EnhancedTransformer(nn.Module): 
    def __init__(self, config):
        super().__init__() 
        # conv-based patch embedding instead of unfold+linear
        self.patch_embed = ConvPatchEmbedding(
            image_size=config.image_size,
            patch_size=config.patch_size,
            stride=config.stride,
            in_channels=config.in_channels,
            embed_dim=config.embed_dim,
        ) 
        num_tokens = self.patch_embed.num_patches
        print("Enhanced - Number of tokens: %d" % num_tokens) 
        self.pos_embed = nn.Parameter(torch.zeros(1, num_tokens, config.embed_dim))
        self._init_sinusoidal_pos(num_tokens, config.embed_dim) 
        self.pos_dropout = nn.Dropout(config.dropout) 
        # layer norm before encoder
        self.pre_norm = nn.LayerNorm(config.embed_dim) 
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
        # attention pooling instead of simple mean
        self.attn_pool = AttentionPool(config.embed_dim) 
        self.norm = nn.LayerNorm(config.embed_dim) 
        self.classifier = nn.Sequential(
            nn.Linear(config.embed_dim, config.mlp_dim),
            nn.GELU(),
            nn.Dropout(config.dropout),
            nn.Linear(config.mlp_dim, config.mlp_dim),
            nn.GELU(),
            nn.Dropout(config.dropout),
            nn.Linear(config.mlp_dim, config.num_classes),
        ) 
    # initializes positional embeddings 
    def _init_sinusoidal_pos(self, num_tokens, embed_dim):
        pe = torch.zeros(num_tokens, embed_dim)
        pos = torch.arange(0, num_tokens, dtype=torch.float).unsqueeze(1)
        div = torch.exp(torch.arange(0, embed_dim, 2).float() * (-math.log(10000.0) / embed_dim))
        pe[:, 0::2] = torch.sin(pos * div)
        pe[:, 1::2] = torch.cos(pos * div[:embed_dim // 2])
        self.pos_embed.data.copy_(pe.unsqueeze(0)) 
    # forward pass
    def forward(self, x):
        x = self.patch_embed(x)
        x = x + self.pos_embed
        x = self.pos_dropout(x)
        x = self.pre_norm(x)
        x = self.encoder(x)
        x = self.attn_pool(x)
        x = self.norm(x)
        x = self.classifier(x)
        return F.log_softmax(x, dim=1) 
# runs a full training loop and returns final accuracy
def train_and_eval(model, device, train_loader, test_loader, config):
    optimizer = optim.AdamW(model.parameters(), lr=config.lr, weight_decay=config.weight_decay)
    train_accs, test_accs, losses = [], [], [] 
    for epoch in range(1, config.epochs + 1):
        tr_loss, tr_acc = train_epoch(model, device, train_loader, optimizer)
        te_acc = test_model(model, device, test_loader)[1] if False else 0
        # eval
        model.eval()
        correct = 0
        with torch.no_grad():
            for data, target in test_loader:
                data, target = data.to(device), target.to(device)
                correct += model(data).argmax(dim=1).eq(target).sum().item()
        te_acc = 100. * correct / len(test_loader.dataset) 
        losses.append(tr_loss)
        train_accs.append(tr_acc)
        test_accs.append(te_acc)
        print(f'  Epoch {epoch}: train={tr_acc:.1f}% test={te_acc:.1f}%') 
    return losses, train_accs, test_accs 
# main function
def main(argv): 
    config = NetConfig(device='cpu', epochs=15)
    torch.manual_seed(config.seed)
    device = torch.device(config.device) 
    # load data
    transform = torchvision.transforms.Compose([
        torchvision.transforms.ToTensor(),
        torchvision.transforms.Normalize((0.1307,), (0.3081,))
    ])
    train_set = torchvision.datasets.MNIST('data', train=True, download=True, transform=transform)
    test_set = torchvision.datasets.MNIST('data', train=False, download=True, transform=transform)
    train_loader = torch.utils.data.DataLoader(train_set, batch_size=config.batch_size, shuffle=True)
    test_loader = torch.utils.data.DataLoader(test_set, batch_size=1000, shuffle=False) 
    # train baseline first so we can compare
    print('=== Baseline Transformer ===')
    baseline = NetTransformer(config).to(device)
    print(f'Baseline params: {sum(p.numel() for p in baseline.parameters()):,}')
    b_losses, b_train, b_test = train_and_eval(baseline, device, train_loader, test_loader, config) 
    # train enhanced transformer
    print('\n=== Enhanced Transformer ===')
    torch.manual_seed(config.seed)
    enhanced = EnhancedTransformer(config).to(device)
    print(f'Enhanced params: {sum(p.numel() for p in enhanced.parameters()):,}')
    print(enhanced)
    e_losses, e_train, e_test = train_and_eval(enhanced, device, train_loader, test_loader, config) 
    # plot comparison
    epochs = range(1, config.epochs + 1)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4)) 
    ax1.plot(epochs, b_losses, 'o-', color='steelblue', label='Baseline')
    ax1.plot(epochs, e_losses, 'o-', color='coral', label='Enhanced')
    ax1.set_xlabel('Epoch')
    ax1.set_ylabel('Loss')
    ax1.set_title('Training Loss')
    ax1.legend() 
    ax2.plot(epochs, b_test, 'o-', color='steelblue', label='Baseline')
    ax2.plot(epochs, e_test, 'o-', color='coral', label='Enhanced')
    ax2.set_xlabel('Epoch')
    ax2.set_ylabel('Test Accuracy (%)')
    ax2.set_title('Baseline vs Enhanced Transformer')
    ax2.legend() 
    plt.tight_layout()
    plt.savefig('enhanced_transformer_results.png')
    plt.show() 
    print(f'\nFinal comparison:')
    print(f'  Baseline: {b_test[-1]:.2f}%')
    print(f'  Enhanced: {e_test[-1]:.2f}%') 
    return 
if __name__ == "__main__":
    main(sys.argv) 
    