# Gaurang Ghadi
# CS 5330 Project 5
# April 2026 
# Project 5 Task 2: examine and analyze the trained network 
import sys
import torch
import torchvision
import matplotlib.pyplot as plt
import numpy as np
from train_mnist import MyNetwork 
# plots the 10 conv1 filters in a grid
def show_filters(model):
    weights = model.conv1.weight.detach().cpu()
    print(f'Conv1 weight shape: {weights.shape}') 
    fig, axes = plt.subplots(3, 4, figsize=(8, 6))
    for i in range(10):
        r, c = i // 4, i % 4
        filt = weights[i, 0].numpy()
        print(f'\nFilter {i}:')
        print(filt)
        axes[r][c].imshow(filt)
        axes[r][c].set_title(f'Filter {i}')
        axes[r][c].set_xticks([])
        axes[r][c].set_yticks([]) 
    # hide extra subplots
    for i in range(10, 12):
        r, c = i // 4, i % 4
        axes[r][c].axis('off') 
    plt.suptitle('Conv1 Filters (5x5)')
    plt.tight_layout()
    fig.savefig('conv1_filters.png')
    plt.show() 
# apply 10 filters to first training image and show results
def show_filter_effects(model):
    import cv2
    transform = torchvision.transforms.Compose([
        torchvision.transforms.ToTensor(),
        torchvision.transforms.Normalize((0.1307,), (0.3081,))
    ])
    train_set = torchvision.datasets.MNIST('data', train=True, download=True, transform=transform)
    img = train_set[0][0].squeeze().numpy() 
    weights = model.conv1.weight.detach().cpu() 
    fig, axes = plt.subplots(5, 4, figsize=(10, 12)) 
    with torch.no_grad():
        for i in range(10):
            filt = weights[i, 0].numpy()
            filtered = cv2.filter2D(img, -1, filt) 
            row = i // 2
            col_offset = (i % 2) * 2 
            # filter on left, result on right
            axes[row][col_offset].imshow(filt)
            axes[row][col_offset].set_xticks([])
            axes[row][col_offset].set_yticks([]) 
            axes[row][col_offset + 1].imshow(filtered, cmap='gray')
            axes[row][col_offset + 1].set_xticks([])
            axes[row][col_offset + 1].set_yticks([]) 
    plt.suptitle('Effect of Conv1 Filters on First Training Image')
    plt.tight_layout()
    plt.savefig('conv1_filter_results.png')
    plt.show() 
# main function: loads model and runs analysis 
def main(argv): 
    device = torch.device("cpu") 
    model = MyNetwork().to(device)
    model.load_state_dict(torch.load('mnist_model.pth', map_location=device))
    model.eval() 
    # print model structure
    print('Model structure:')
    print(model)
    print() 
    print('Conv1 Filters:')
    show_filters(model) 
    print('\nFilter Effects:')
    show_filter_effects(model) 
    return 
if __name__ == "__main__":
    main(sys.argv) 