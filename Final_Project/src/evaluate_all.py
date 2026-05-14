# Gaurang Ghadi
# CS 5330 Final Project
# April 2026 
# Final Project: evaluate all 6 trained models on GTSRB test set 
import sys
import os
import csv
import torch
import torchvision
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt 
import numpy as np
from sklearn.metrics import confusion_matrix
import seaborn as sns
from train_gtsrb import CustomCNN
from train_resnet import ResNetGTSRB
from train_vit import NetConfig, NetTransformer
from explore_data import CLASS_NAMES 
# run the model on the test set, return preds and targets
def get_predictions(model, device, loader):
    model.eval()
    all_preds = []
    all_targets = []
    with torch.no_grad():
        for data, target in loader:
            data, target = data.to(device), target.to(device)
            output = model(data)
            pred = output.argmax(dim=1)
            all_preds.extend(pred.cpu().tolist())
            all_targets.extend(target.cpu().tolist())
    return all_preds, all_targets 
# plot confusion matrix as heatmap 
def plot_confusion_matrix(preds, targets, title, filename):
    cm = confusion_matrix(targets, preds, labels=list(range(43))) 
    cm_norm = cm.astype(float) / cm.sum(axis=1, keepdims=True).clip(min=1) 
    fig, ax = plt.subplots(figsize=(12, 10))
    sns.heatmap(cm_norm, cmap='Blues', square=True, vmin=0, vmax=1,
                xticklabels=range(43), yticklabels=range(43), ax=ax)
    ax.set_xlabel('Predicted')
    ax.set_ylabel('True')
    ax.set_title(title)
    plt.tight_layout()
    plt.savefig(filename)
    plt.show()
    return cm 
# compute per-class accuracy from confusion matrix 
def per_class_accuracy(cm):
    return np.diag(cm) / cm.sum(axis=1).clip(min=1) 
def plot_per_class(pca, title, filename):
    fig, ax = plt.subplots(figsize=(14, 5))
    colors = ['crimson' if v < 0.9 else 'steelblue' for v in pca]
    ax.bar(range(43), pca, color=colors)
    ax.axhline(0.9, color='gray', linestyle='--', linewidth=0.7)
    ax.set_ylim(0, 1.0)
    ax.set_xlabel('Class index')
    ax.set_ylabel('Accuracy')
    ax.set_title(title + '  (red = <90%)')
    ax.set_xticks(range(43))
    ax.set_xticklabels(range(43), fontsize=7)
    plt.tight_layout()
    plt.savefig(filename)
    plt.show() 
# find top-5 hardest classes with confusion target 
def find_hardest_classes(cm, k=5):
    pca = per_class_accuracy(cm)
    order = np.argsort(pca) 
    results = []
    for cls in order[:k]:
        row = cm[cls].copy()
        row[cls] = 0
        most_confused = int(np.argmax(row)) if row.sum() > 0 else -1
        results.append({
            'class': int(cls),
            'class_name': CLASS_NAMES[cls],
            'accuracy': float(pca[cls]),
            'support': int(cm[cls].sum()),
            'confused_with': most_confused,
            'confused_with_name': CLASS_NAMES[most_confused] if most_confused >= 0 else 'n/a'
        })
    return results 
def load_model(model_name, device):
    if model_name.startswith('cnn'):
        model = CustomCNN()
    elif model_name.startswith('resnet'):
        model = ResNetGTSRB(num_classes=43)
    elif model_name.startswith('vit'):
        config = NetConfig()
        model = NetTransformer(config)
    else:
        raise ValueError(f'Unknown model: {model_name}') 
    ckpt = f'gtsrb_{model_name}_model.pth'
    model.load_state_dict(torch.load(ckpt, map_location=device))
    return model.to(device) 
def evaluate_one(model_name, test_loader, device):
    print(f'\n=== Evaluating: {model_name} ===')
    model = load_model(model_name, device)
    num_params = sum(p.numel() for p in model.parameters()) 
    time_file = f'gtsrb_{model_name}_time.txt'
    train_time = None
    if os.path.exists(time_file):
        with open(time_file) as f:
            train_time = float(f.read().strip()) 
    preds, targets = get_predictions(model, device, test_loader)
    accuracy = sum(int(p == t) for p, t in zip(preds, targets)) / len(targets)
    print(f'Test accuracy: {accuracy*100:.2f}%')
    print(f'Params: {num_params:,}')
    if train_time is not None:
        print(f'Training time: {train_time:.1f}s ({train_time/60:.1f} min)')
    else:
        print('Training time: not recorded (train script did not save time file)') 
    # confusion matrix and per-class plots 
    cm = plot_confusion_matrix(preds, targets,
                               f'Confusion Matrix - {model_name}',
                               f'cm_{model_name}.png')
    pca = per_class_accuracy(cm)
    plot_per_class(pca, f'Per-class accuracy - {model_name}',
                   f'pca_{model_name}.png')  
    print('\nPer-class accuracy:')
    for i, a in enumerate(pca):
        marker = ' <-- BELOW 90%' if a < 0.9 else ''
        print(f'  {i:2d} {CLASS_NAMES[i]:25s}: {a*100:5.2f}%{marker}') 
    # hardest classes 
    hardest = find_hardest_classes(cm, k=5)
    print('\nTop 5 hardest classes:')
    for h in hardest:
        print(f"  class {h['class']:2d} {h['class_name']:25s}: {h['accuracy']*100:5.2f}% "
              f"(confused with class {h['confused_with']}: {h['confused_with_name']})") 
    return {
        'model': model_name,
        'test_accuracy': accuracy,
        'num_params': num_params,
        'train_time': train_time,
        'per_class_accuracy': pca,
        'hardest_classes': hardest,
    } 
# plot comparison bar chart of all models 
def plot_comparison(all_results):
    fig, ax = plt.subplots(figsize=(10, 5))
    names = [r['model'] for r in all_results]
    accs = [r['test_accuracy'] * 100 for r in all_results] 
    # color: aug = blue, no-aug = red
    colors = ['steelblue' if 'aug' in n else 'lightcoral' for n in names]
    ax.bar(range(len(names)), accs, color=colors)
    ax.set_xticks(range(len(names)))
    ax.set_xticklabels(names, rotation=30, ha='right')
    ax.set_ylim(80, 100)
    ax.set_ylabel('Test Accuracy (%)')
    ax.set_title('GTSRB Test Accuracy - All Models')
    for i, a in enumerate(accs):
        ax.text(i, a + 0.3, f'{a:.2f}%', ha='center', fontsize=9)
    plt.tight_layout()
    plt.savefig('gtsrb_comparison.png')
    plt.show() 
# main function 
def main(argv):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu") 
    transform_32 = torchvision.transforms.Compose([
        torchvision.transforms.Resize((32, 32)),
        torchvision.transforms.ToTensor(),
        torchvision.transforms.Normalize((0.485, 0.456, 0.406), (0.229, 0.224, 0.225))
    ])
    transform_96 = torchvision.transforms.Compose([
        torchvision.transforms.Resize((96, 96)),
        torchvision.transforms.ToTensor(),
        torchvision.transforms.Normalize((0.485, 0.456, 0.406), (0.229, 0.224, 0.225))
    ])
    test_set_32 = torchvision.datasets.GTSRB('data', split='test', download=True, transform=transform_32)
    test_set_96 = torchvision.datasets.GTSRB('data', split='test', download=True, transform=transform_96)
    test_loader_32 = torch.utils.data.DataLoader(test_set_32, batch_size=128, shuffle=False)
    test_loader_96 = torch.utils.data.DataLoader(test_set_96, batch_size=128, shuffle=False) 
    # evaluate each model that has a saved checkpoint 
    model_names = ['cnn', 'cnn_aug', 'resnet', 'resnet_aug', 'vit', 'vit_aug']
    all_results = [] 
    for name in model_names:
        ckpt = f'gtsrb_{name}_model.pth'
        if not os.path.exists(ckpt):
            print(f'[skip] {ckpt} not found - train it first')
            continue 
        loader = test_loader_96 if name.startswith('resnet') else test_loader_32
        res = evaluate_one(name, loader, device)
        all_results.append(res) 
    if len(all_results) >= 2:
        plot_comparison(all_results) 
    print('\n=== SUMMARY ===')
    print(f'{"Model":<15} {"Params":>12} {"Test Acc":>10} {"Train Time":>14}')
    print('-' * 55)
    for r in all_results:
        t_str = f'{r["train_time"]:.0f}s' if r["train_time"] is not None else 'n/a'
        print(f'{r["model"]:<15} {r["num_params"]:>12,} {r["test_accuracy"]*100:>9.2f}% {t_str:>14}') 
    # save summary CSV  
    with open('gtsrb_results.csv', 'w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(['model', 'num_params', 'test_accuracy', 'train_time_s'])
        for r in all_results:
            t_val = f'{r["train_time"]:.2f}' if r["train_time"] is not None else ''
            writer.writerow([r['model'], r['num_params'],
                             f'{r["test_accuracy"]:.4f}', t_val])
    print('\nSummary saved to gtsrb_results.csv') 
    with open('gtsrb_hardest_classes.csv', 'w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(['model', 'class', 'class_name', 'accuracy',
                         'confused_with', 'confused_with_name'])
        for r in all_results:
            for h in r['hardest_classes']:
                writer.writerow([r['model'], h['class'], h['class_name'],
                                 f'{h["accuracy"]:.4f}', h['confused_with'],
                                 h['confused_with_name']])
    print('Hardest classes saved to gtsrb_hardest_classes.csv') 
    return 
if __name__ == "__main__":
    main(sys.argv) 

    