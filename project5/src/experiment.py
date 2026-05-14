# Gaurang Ghadi
# CS 5330 Project 5
# April 2026 
# Project 5 Task 5: experiment with ALL network architecture dimensions on Fashion MNIST 
# covers all 12 suggested dimensions from the spec 
import sys
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
import torchvision
import matplotlib.pyplot as plt
import numpy as np
import csv
import time 
# configurable CNN: can change any dimension for experiments 
class FlexNetwork(nn.Module): 
    def __init__(self, num_conv=2, filter_size=5, conv_stride=1,
                 filters_per_layer=None, hidden_size=50, dropout_rate=0.5,
                 extra_dropout=False, pool_size=2, pool_config='both',
                 activation='relu'):
        super().__init__() 
        if filters_per_layer is None:
            filters_per_layer = [10, 20, 30, 40][:num_conv] 
        self.num_conv = num_conv
        self.pool_config = pool_config
        self.extra_dropout = extra_dropout 
        act_map = {
            'relu': nn.ReLU(),
            'leaky_relu': nn.LeakyReLU(0.1),
            'elu': nn.ELU(),
            'gelu': nn.GELU(),
            'tanh': nn.Tanh(),
        }
        self.act = act_map.get(activation, nn.ReLU()) 
        # build conv layers
        self.convs = nn.ModuleList()
        self.pools = nn.ModuleList()
        in_ch = 1
        for i in range(num_conv):
            out_ch = filters_per_layer[i] if i < len(filters_per_layer) else filters_per_layer[-1]
            pad = filter_size // 2
            self.convs.append(nn.Conv2d(in_ch, out_ch, kernel_size=filter_size,
                                        stride=conv_stride, padding=pad))
            # decide if this layer gets pooling
            use_pool = False
            if pool_config == 'both':
                use_pool = True
            elif pool_config == 'first_only' and i == 0:
                use_pool = True
            elif pool_config == 'last_only' and i == num_conv - 1:
                use_pool = True
            elif pool_config == 'none':
                use_pool = False 
            if use_pool:
                self.pools.append(nn.MaxPool2d(pool_size))
            else:
                self.pools.append(None)
            in_ch = out_ch 
        self.dropout2d = nn.Dropout2d(p=dropout_rate)
        self.dropout1d = nn.Dropout(p=dropout_rate) if extra_dropout else None 
        # figure out flatten size by running a dummy input thru conv layers
        dummy = torch.zeros(1, 1, 28, 28)
        flat_size = self._conv_forward(dummy).shape[1] 
        self.fc1 = nn.Linear(flat_size, hidden_size)
        self.fc2 = nn.Linear(hidden_size, 10) 
    def _conv_forward(self, x):
        for i in range(self.num_conv):
            x = self.convs[i](x)
            if self.pools[i] is not None:
                x = self.pools[i](x)
            x = self.act(x) 
            if i == self.num_conv - 1:
                x = self.dropout2d(x)
        return x.view(x.size(0), -1) 
    # computes a forward pass for the network 
    def forward(self, x):
        for i in range(self.num_conv):
            x = self.convs[i](x)
            if self.pools[i] is not None:
                x = self.pools[i](x)
            x = self.act(x)
            if i == self.num_conv - 1:
                x = self.dropout2d(x)
        x = x.view(x.size(0), -1)
        x = self.act(self.fc1(x))
        if self.dropout1d is not None:
            x = self.dropout1d(x)
        x = self.fc2(x)
        return F.log_softmax(x, dim=1) 
# trains and evaluates a model, returns test acc
def run_experiment(config, train_loader, test_loader, device, n_epochs=5, bs_override=None):
    try:
        model = FlexNetwork(**config).to(device)
    except Exception as e:
        print(f'  FAILED: {e}')
        return -1, -1 
    optimizer = optim.SGD(model.parameters(), lr=0.01, momentum=0.5) 
    if bs_override is not None:
        ds = train_loader.dataset
        train_loader = torch.utils.data.DataLoader(ds, batch_size=bs_override, shuffle=True) 
    for epoch in range(1, n_epochs + 1):
        model.train()
        for data, target in train_loader:
            data, target = data.to(device), target.to(device)
            optimizer.zero_grad()
            loss = F.nll_loss(model(data), target)
            loss.backward()
            optimizer.step() 
    # eval
    model.eval()
    correct_tr = 0
    correct_te = 0
    with torch.no_grad():
        for data, target in train_loader:
            data, target = data.to(device), target.to(device)
            correct_tr += model(data).argmax(dim=1).eq(target).sum().item()
        for data, target in test_loader:
            data, target = data.to(device), target.to(device)
            correct_te += model(data).argmax(dim=1).eq(target).sum().item() 
    tr_acc = 100. * correct_tr / len(train_loader.dataset)
    te_acc = 100. * correct_te / len(test_loader.dataset)
    return te_acc, tr_acc 
# sweeps one dimension and returns results
def sweep_dimension(dim_name, dim_values, base_config, train_loader, test_loader,
                    device, n_epochs=5, all_results=None):
    print(f'\n=== Sweeping: {dim_name} ===')
    sweep_results = []
    for val in dim_values:
        config = base_config.copy() 
        if dim_name == 'num_conv':
            config['num_conv'] = val
            fpl = [10, 20, 30, 40][:val]
            config['filters_per_layer'] = fpl
        elif dim_name == 'filter_size':
            config['filter_size'] = val
        elif dim_name == 'conv_stride':
            config['conv_stride'] = val
        elif dim_name == 'filter_count':
            config['filters_per_layer'] = list(val)
            config['num_conv'] = len(val)
        elif dim_name == 'hidden_size':
            config['hidden_size'] = val
        elif dim_name == 'dropout_rate':
            config['dropout_rate'] = val
        elif dim_name == 'extra_dropout':
            config['extra_dropout'] = val
        elif dim_name == 'pool_size':
            config['pool_size'] = val
        elif dim_name == 'pool_config':
            config['pool_config'] = val
        elif dim_name == 'activation':
            config['activation'] = val
        elif dim_name == 'epochs':
            n_epochs = val
        elif dim_name == 'batch_size':
            pass 
        start = time.time()
        bs_override = val if dim_name == 'batch_size' else None
        te_acc, tr_acc = run_experiment(config, train_loader, test_loader, device,
                                        n_epochs=n_epochs, bs_override=bs_override)
        elapsed = time.time() - start
        label = str(val)
        print(f'  {dim_name}={label}: test_acc={te_acc:.2f}% time={elapsed:.1f}s')
        sweep_results.append((label, te_acc, tr_acc, elapsed))
        if all_results is not None:
            all_results.append({'dimension': dim_name, 'value': label,
                                'test_acc': te_acc, 'train_acc': tr_acc, 'time': elapsed}) 
    return sweep_results 
# main function: runs sweeps across all 12 dimensions 
def main(argv): 
    torch.manual_seed(42)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu") 
    # use fashion mnist
    transform = torchvision.transforms.Compose([
        torchvision.transforms.ToTensor(),
        torchvision.transforms.Normalize((0.2860,), (0.3530,))
    ])
    train_set = torchvision.datasets.FashionMNIST('data', train=True, download=True, transform=transform)
    test_set = torchvision.datasets.FashionMNIST('data', train=False, download=True, transform=transform)
    train_loader = torch.utils.data.DataLoader(train_set, batch_size=64, shuffle=True)
    test_loader = torch.utils.data.DataLoader(test_set, batch_size=1000, shuffle=False) 
    # baseline config 
    base = {
        'num_conv': 2,
        'filter_size': 5,
        'conv_stride': 1,
        'filters_per_layer': [10, 20],
        'hidden_size': 50,
        'dropout_rate': 0.5,
        'extra_dropout': False,
        'pool_size': 2,
        'pool_config': 'both',
        'activation': 'relu',
    }
    n_epochs = 5
    all_results = [] 
    # total: 50 experiments (within the 50-100 range)
    # each experiment trains for 5 epochs unless testing epoch count 
    # 1 Number of conv layers 
    r1 = sweep_dimension('num_conv', [1, 2, 3, 4], base, train_loader, test_loader, device, n_epochs, all_results) 
    # 2 Convolution stride 
    r2 = sweep_dimension('conv_stride', [1, 2], base, train_loader, test_loader, device, n_epochs, all_results) 
    # 3 Size of conv filters 
    r3 = sweep_dimension('filter_size', [3, 5, 7], base, train_loader, test_loader, device, n_epochs, all_results) 
    # 4 Number of conv filters 
    r4 = sweep_dimension('filter_count', [(5, 10), (10, 20), (15, 30), (20, 40), (30, 60), (40, 80)],
                         base, train_loader, test_loader, device, n_epochs, all_results) 
    # 5 Hidden layer size 
    r5 = sweep_dimension('hidden_size', [25, 50, 100, 200, 400], base, train_loader, test_loader, device, n_epochs, all_results) 
    # 6 Dropout rate 
    r6 = sweep_dimension('dropout_rate', [0.0, 0.1, 0.25, 0.5, 0.75], base, train_loader, test_loader, device, n_epochs, all_results) 
    # 7 Extra dropout layers 
    r7 = sweep_dimension('extra_dropout', [False, True], base, train_loader, test_loader, device, n_epochs, all_results) 
    # 8 Pooling layer size 
    r8 = sweep_dimension('pool_size', [2, 3, 4], base, train_loader, test_loader, device, n_epochs, all_results) 
    # 9 Number of pooling layers
    r9 = sweep_dimension('pool_config', ['both', 'first_only', 'last_only', 'none'],
                         base, train_loader, test_loader, device, n_epochs, all_results) 
    # 10 Activation function 
    r10 = sweep_dimension('activation', ['relu', 'leaky_relu', 'elu', 'gelu', 'tanh'],
                          base, train_loader, test_loader, device, n_epochs, all_results) 
    # 11 Number of epochs 
    r11 = sweep_dimension('epochs', [1, 3, 5, 8, 10, 15], base, train_loader, test_loader, device, n_epochs, all_results) 
    # 12 Batch size 
    r12 = sweep_dimension('batch_size', [16, 32, 64, 128, 256], base, train_loader, test_loader, device, n_epochs, all_results) 
    # count total
    total = len(all_results)
    print(f'\n=== TOTAL EXPERIMENTS: {total} ===')
    print('(took a while...)') 
    # save to csv
    with open('experiment_results.csv', 'w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=['dimension', 'value', 'test_acc', 'train_acc', 'time'])
        writer.writeheader()
        writer.writerows(all_results)
    print(f'Results saved to experiment_results.csv') 
    # PLOTTING 
    all_sweeps = [
        ('Num conv layers', r1),
        ('Conv stride', r2),
        ('Filter size', r3),
        ('Num filters', r4),
        ('Hidden size', r5),
        ('Dropout rate', r6),
        ('Extra dropout', r7),
        ('Pool size', r8),
        ('Pool config', r9),
        ('Activation', r10),
        ('Epochs', r11),
        ('Batch size', r12),
    ] 
    fig, axes = plt.subplots(3, 4, figsize=(20, 12)) 
    for idx, (title, results) in enumerate(all_sweeps):
        r, c = idx // 4, idx % 4
        ax = axes[r][c]
        labels = [res[0] for res in results]
        accs = [res[1] for res in results] 
        valid = [(l, a) for l, a in zip(labels, accs) if a >= 0]
        if not valid:
            ax.set_title(title)
            ax.text(0.5, 0.5, 'All failed', ha='center', va='center', transform=ax.transAxes)
            continue 
        labels, accs = zip(*valid)
        colors = plt.cm.viridis(np.linspace(0.2, 0.8, len(labels)))
        ax.bar(range(len(labels)), accs, color=colors)
        ax.set_xticks(range(len(labels)))
        ax.set_xticklabels(labels, rotation=45, ha='right', fontsize=7)
        ax.set_ylabel('Test Acc (%)')
        ax.set_title(title, fontsize=10) 
        best_idx = np.argmax(accs)
        ax.bar(best_idx, accs[best_idx], color='orange', edgecolor='black', linewidth=1.5) 
    plt.suptitle('Fashion MNIST - All 12 Architecture Dimensions', fontsize=14)
    plt.tight_layout()
    plt.savefig('experiment_plots.png', dpi=150)
    plt.show() 
    # print summary 
    print('\n=== BEST PER DIMENSION ===')
    for title, results in all_sweeps:
        valid = [(l, a) for l, a, _, _ in results if a >= 0]
        if valid:
            best = max(valid, key=lambda x: x[1])
            print(f'  {title}: best={best[0]} ({best[1]:.2f}%)') 
    return 
if __name__ == "__main__":
    main(sys.argv)
