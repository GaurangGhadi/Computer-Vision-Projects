# Gaurang Ghadi
# CS 5330 Final Project
# April 2026 
# Final Project: explore GTSRB dataset  
import sys
import torch
import torchvision
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt 
import numpy as np 
# official GTSRB class names 
CLASS_NAMES = [
    'Speed limit 20', 'Speed limit 30', 'Speed limit 50', 'Speed limit 60',
    'Speed limit 70', 'Speed limit 80', 'End speed limit 80', 'Speed limit 100',
    'Speed limit 120', 'No passing', 'No passing >3.5t', 'Right of way',
    'Priority road', 'Yield', 'Stop', 'No vehicles',
    'No vehicles >3.5t', 'No entry', 'General caution', 'Dangerous curve L',
    'Dangerous curve R', 'Double curve', 'Bumpy road', 'Slippery road',
    'Road narrows R', 'Road work', 'Traffic signals', 'Pedestrians',
    'Children crossing', 'Bicycles crossing', 'Ice/snow', 'Wild animals',
    'End restrictions', 'Turn right ahead', 'Turn left ahead', 'Ahead only',
    'Go straight or R', 'Go straight or L', 'Keep right', 'Keep left',
    'Roundabout', 'End no passing', 'End no passing >3.5t'
] 
# count images per class in a GTSRB split
def count_classes(dataset, num_classes=43):
    counts = np.zeros(num_classes, dtype=np.int64) 
    samples = getattr(dataset, '_samples', None)
    if samples is not None:
        for _path, cls in samples:
            counts[int(cls)] += 1
    else: 
        for _img, cls in dataset:
            counts[int(cls)] += 1
    return counts 
# plot class distribution bar chart
def plot_class_distribution(counts):
    fig, ax = plt.subplots(figsize=(14, 5))
    colors = ['crimson' if c < 300 else 'steelblue' for c in counts]
    ax.bar(range(len(counts)), counts, color=colors)
    ax.set_xlabel('Class index')
    ax.set_ylabel('Number of training images')
    ax.set_title('GTSRB Training Set - Class Distribution (red = <300 images)')
    ax.set_xticks(range(len(counts)))
    ax.set_xticklabels(range(len(counts)), fontsize=7)
    plt.tight_layout()
    plt.savefig('gtsrb_class_distribution.png')
    plt.show() 
# plot one example image from each class in a grid 
def plot_sample_grid(dataset): 
    found = {}
    samples = getattr(dataset, '_samples', None)
    if samples is not None:
        for idx, pair in enumerate(samples):
            c = int(pair[1])
            if c not in found:
                found[c] = idx
            if len(found) == 43:
                break 
    fig, axes = plt.subplots(5, 9, figsize=(16, 10))
    axes = axes.flatten()
    for cls in range(43):
        img, _ = dataset[found[cls]] 
        if isinstance(img, torch.Tensor):
            img = img.clone()
            for t, m, s in zip(img, [0.485, 0.456, 0.406], [0.229, 0.224, 0.225]):
                t.mul_(s).add_(m)
            img = img.permute(1, 2, 0).clamp(0, 1).numpy()
        axes[cls].imshow(img)
        axes[cls].set_title(f'{cls}', fontsize=8)
        axes[cls].set_xticks([])
        axes[cls].set_yticks([])
    for a in axes[43:]:
        a.axis('off')
    plt.suptitle('GTSRB - One Example Per Class (43 classes)', fontsize=14)
    plt.tight_layout()
    plt.savefig('gtsrb_sample_grid.png')
    plt.show() 
# main function 
def main(argv):
    print('Loading GTSRB dataset (downloads first time)...') 
    transform = torchvision.transforms.Compose([
        torchvision.transforms.Resize((32, 32)),
        torchvision.transforms.ToTensor(),
        torchvision.transforms.Normalize((0.485, 0.456, 0.406), (0.229, 0.224, 0.225))
    ]) 
    train_set = torchvision.datasets.GTSRB('data', split='train', download=True, transform=transform)
    test_set = torchvision.datasets.GTSRB('data', split='test', download=True, transform=transform) 
    print(f'Train set: {len(train_set)} images')
    print(f'Test set:  {len(test_set)} images') 
    print('\nCounting images per class...')
    counts = count_classes(train_set) 
    print(f'Min count: {counts.min()} (class {counts.argmin()}: {CLASS_NAMES[counts.argmin()]})')
    print(f'Max count: {counts.max()} (class {counts.argmax()}: {CLASS_NAMES[counts.argmax()]})')
    print(f'Imbalance ratio: {counts.max() / counts.min():.2f}x')
    print(f'Classes with <300 samples: {int((counts < 300).sum())} / 43') 
    plot_class_distribution(counts)
    plot_sample_grid(train_set) 
    print('\nClass counts:')
    for i, c in enumerate(counts):
        marker = ' <-- under 300' if c < 300 else ''
        print(f'  {i:2d} {CLASS_NAMES[i]:25s}: {c}{marker}') 
    return 
if __name__ == "__main__":
    main(sys.argv)
