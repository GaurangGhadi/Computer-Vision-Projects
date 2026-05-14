# Gaurang Ghadi
# CS 5330 Project 5
# April 2026 
# Project 5 Extension: examine a pre-trained ResNet18's first conv layers 
import sys
import torch
import torchvision
import torchvision.models as models
import matplotlib.pyplot as plt
import numpy as np 
# shows filters from a conv layer as a grid
def show_conv_filters(weights, title, filename):
    n_filters = weights.shape[0]
    n_channels = weights.shape[1]
    cols = 8
    rows = (n_filters + cols - 1) // cols 
    fig, axes = plt.subplots(rows, cols, figsize=(2 * cols, 2 * rows))
    if rows == 1:
        axes = [axes] 
    for i in range(n_filters):
        r, c = i // cols, i % cols
        filt = weights[i]
        # for multi-channel filters, average across channels for display
        if n_channels > 1:
            filt = filt.mean(axis=0)
        else:
            filt = filt[0]
        axes[r][c].imshow(filt)
        axes[r][c].set_xticks([])
        axes[r][c].set_yticks([]) 
    for i in range(n_filters, rows * cols):
        r, c = i // cols, i % cols
        axes[r][c].axis('off') 
    plt.suptitle(title)
    plt.tight_layout()
    plt.savefig(filename)
    plt.show() 
# applies filters to an image and shows results 
def show_filter_effects(weights, img, title, filename, max_filters=16):
    import cv2
    n = min(weights.shape[0], max_filters)
    n_channels = weights.shape[1]
    cols = 4
    rows = (n + 1 + cols - 1) // cols 
    fig, axes = plt.subplots(rows, cols, figsize=(3 * cols, 3 * rows))
    if rows == 1:
        axes = [axes] 
    # show original
    if len(img.shape) == 3:
        axes[0][0].imshow(img)
    else:
        axes[0][0].imshow(img, cmap='gray')
    axes[0][0].set_title('Original', fontsize=8)
    axes[0][0].set_xticks([])
    axes[0][0].set_yticks([]) 
    with torch.no_grad():
        for i in range(n):
            filt = weights[i] 
            if n_channels > 1:
                filt_2d = filt.mean(axis=0)
            else:
                filt_2d = filt[0] 
            # apply to grayscale version of image 
            if len(img.shape) == 3:
                gray = cv2.cvtColor((img * 255).astype(np.uint8), cv2.COLOR_RGB2GRAY).astype(np.float32) / 255.0
            else:
                gray = img
            filtered = cv2.filter2D(gray, -1, filt_2d) 
            idx = i + 1
            r, c = idx // cols, idx % cols
            axes[r][c].imshow(filtered, cmap='gray')
            axes[r][c].set_title(f'Filter {i}', fontsize=7)
            axes[r][c].set_xticks([])
            axes[r][c].set_yticks([]) 
    for i in range(n + 1, rows * cols):
        r, c = i // cols, i % cols
        axes[r][c].axis('off') 
    plt.suptitle(title)
    plt.tight_layout()
    plt.savefig(filename)
    plt.show() 
# main function
def main(argv): 
    # load pre-trained resnet18
    print('Loading pre-trained ResNet18...')
    try:
        resnet = models.resnet18(weights=models.ResNet18_Weights.DEFAULT)
    except Exception:
        resnet = models.resnet18(pretrained=True)
    resnet.eval() 
    print('Model structure (first few layers):')
    print(f'  conv1: {resnet.conv1}')
    print(f'  bn1: {resnet.bn1}')
    print(f'  layer1[0].conv1: {resnet.layer1[0].conv1}')
    print(f'  layer1[0].conv2: {resnet.layer1[0].conv2}') 
    # get first conv layer weights: [64, 3, 7, 7]
    conv1_weights = resnet.conv1.weight.detach().cpu().numpy()
    print(f'\nconv1 weight shape: {conv1_weights.shape}')
    print(f'  {conv1_weights.shape[0]} filters, {conv1_weights.shape[1]} channels, '
          f'{conv1_weights.shape[2]}x{conv1_weights.shape[3]}') 
    # get second conv layer weights: [64, 64, 3, 3]
    conv2_weights = resnet.layer1[0].conv1.weight.detach().cpu().numpy()
    print(f'\nlayer1[0].conv1 weight shape: {conv2_weights.shape}')
    print(f'  {conv2_weights.shape[0]} filters, {conv2_weights.shape[1]} channels, '
          f'{conv2_weights.shape[2]}x{conv2_weights.shape[3]}') 
    # visualize conv1 filters (64 filters, 7x7, 3 channel > average for display) 
    print('\nVisualizing conv1 filters...')
    show_conv_filters(conv1_weights, 'ResNet18 conv1 Filters (7x7, avg across RGB)',
                      'resnet_conv1_filters.png') 
    # visualize layer1 conv filters (first 64 of the 3x3 filters)
    print('Visualizing layer1[0].conv1 filters...')
    show_conv_filters(conv2_weights, 'ResNet18 layer1[0].conv1 Filters (3x3, avg across channels)',
                      'resnet_conv2_filters.png') 
    transform = torchvision.transforms.Compose([
        torchvision.transforms.ToTensor(),
        torchvision.transforms.Normalize((0.1307,), (0.3081,))
    ])
    mnist = torchvision.datasets.MNIST('data', train=True, download=True, transform=transform)
    mnist_img = mnist[0][0].squeeze().numpy() 
    # show effect of first 16 conv1 filters on mnist digit
    print('Showing filter effects on MNIST digit...')
    show_filter_effects(conv1_weights, mnist_img,
                        'ResNet18 conv1 Effects on MNIST Digit',
                        'resnet_conv1_effects.png', max_filters=16) 
    # also try on a cifar image if available
    try:
        cifar_transform = torchvision.transforms.Compose([torchvision.transforms.ToTensor()])
        cifar = torchvision.datasets.CIFAR10('data', train=True, download=True, transform=cifar_transform)
        cifar_img = cifar[0][0].permute(1, 2, 0).numpy()
        print('Showing filter effects on CIFAR-10 image...')
        show_filter_effects(conv1_weights, cifar_img,
                            'ResNet18 conv1 Effects on CIFAR-10 Image',
                            'resnet_conv1_effects_cifar.png', max_filters=16)
    except Exception as e:
        print(f'Could not load CIFAR-10: {e}') 
    print('\nresnet conv1 has 64 7x7 filters - mostly edge detectors at')
    print('different orientations. the layer1 filters build on those.') 
    return 
if __name__ == "__main__":
    main(sys.argv) 

     