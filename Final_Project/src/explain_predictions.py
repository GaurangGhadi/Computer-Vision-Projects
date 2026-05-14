# Gaurang Ghadi
# CS 5330 Final Project
# April 2026 
# Final Project Extension A: Grad-CAM for the CNN and ResNet, attention rollout for the ViT  
import sys
import os
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image 
# Import existing architectures directly from the training modules 
from train_gtsrb import CustomCNN
from train_resnet import ResNetGTSRB
from train_vit import NetConfig, NetTransformer
from explore_data import CLASS_NAMES 
# which classes to visualize
TARGET_CLASSES = [21, 27, 30]   # Double Curve, Pedestrians, Ice/Snow
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225] 
# Grad-CAM for convolutional models 
class GradCAM: 
    def __init__(self, model, target_layer):
        self.model = model
        self.model.eval()
        self.fmap = None
        self.grad = None
        self._fhook = target_layer.register_forward_hook(self._save_fmap)
        self._bhook = target_layer.register_full_backward_hook(self._save_grad) 
    def _save_fmap(self, module, inp, out):
        self.fmap = out.detach() 
    def _save_grad(self, module, gin, gout):
        self.grad = gout[0].detach() 
    # compute heatmap for a given input image and target class
    def compute(self, x, class_idx):
        self.model.zero_grad()
        logits = self.model(x)
        score = logits[0, class_idx]
        score.backward()
        # weight each channel by its mean gradient, then sum
        weights = self.grad.mean(dim=(2, 3), keepdim=True)   # (1, C, 1, 1)
        cam = (weights * self.fmap).sum(dim=1, keepdim=True) # (1, 1, H, W)
        cam = F.relu(cam)
        cam = F.interpolate(cam, size=x.shape[-2:],
                            mode='bilinear', align_corners=False)
        cam = cam.squeeze().cpu().numpy() 
        cam -= cam.min()
        if cam.max() > 0:
            cam /= cam.max()
        return cam 
    def close(self):
        self._fhook.remove()
        self._bhook.remove() 
def attention_rollout(attn_weights):
    # attn_weights is a list of (1, N, N) tensors, one per transformer layer
    result = torch.eye(attn_weights[0].size(-1))
    for a in attn_weights:
        mat = a[0].cpu() 
        mat = mat + torch.eye(mat.size(-1)) 
        mat = mat / mat.sum(dim=-1, keepdim=True) 
        result = mat @ result 
    return result[0, 1:].numpy() 
# ViT forward pass that also returns per-layer attention weights 
def vit_forward_with_attn(vit, x): 
    tokens = vit.patch_embed(x)
    batch_size = tokens.size(0)
    if vit.use_cls_token:
        cls = vit.cls_token.expand(batch_size, -1, -1)
        tokens = torch.cat([cls, tokens], dim=1)
    tokens = tokens + vit.pos_embed
    tokens = vit.pos_dropout(tokens) 
    attn_maps = []
    h = tokens
    for layer in vit.encoder.layers: 
        h_norm = layer.norm1(h)
        attn_out, attn = layer.self_attn(
            h_norm, h_norm, h_norm,
            need_weights=True,
            average_attn_weights=True,
        )
        attn_maps.append(attn.detach()) 
        h = h + layer.dropout1(attn_out)
        h_norm2 = layer.norm2(h)
        ff = layer.linear2(layer.dropout(layer.activation(layer.linear1(h_norm2))))
        h = h + layer.dropout2(ff) 
    # classifier head 
    if vit.use_cls_token:
        pooled = h[:, 0]
    else:
        pooled = h.mean(dim=1)
    pooled = vit.norm(pooled)
    logits = vit.classifier(pooled)
    return F.log_softmax(logits, dim=1), attn_maps 
# load all three trained models 
def load_models(device):
    cnn = CustomCNN().to(device)
    cnn.load_state_dict(torch.load('gtsrb_cnn_model.pth', map_location=device))
    cnn.eval() 
    resnet = ResNetGTSRB(num_classes=43).to(device)
    resnet.load_state_dict(torch.load('gtsrb_resnet_aug_model.pth',
                                      map_location=device))
    resnet.eval() 
    vit_config = NetConfig()
    vit = NetTransformer(vit_config).to(device)
    vit.load_state_dict(torch.load('gtsrb_vit_model.pth', map_location=device))
    vit.eval() 
    return cnn, resnet, vit 
# find one test-set sample for each target class
def get_target_samples(data_root='data'): 
    tf_raw = torchvision.transforms.Resize((32, 32))
    test_raw = torchvision.datasets.GTSRB(data_root, split='test',
                                          download=True, transform=tf_raw) 
    tf_32 = torchvision.transforms.Compose([
        torchvision.transforms.Resize((32, 32)),
        torchvision.transforms.ToTensor(),
        torchvision.transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
    ])
    tf_96 = torchvision.transforms.Compose([
        torchvision.transforms.Resize((96, 96)),
        torchvision.transforms.ToTensor(),
        torchvision.transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
    ]) 
    samples = {}
    for pil, lbl in test_raw:
        if lbl in TARGET_CLASSES and lbl not in samples: 
            rgb = np.asarray(pil.convert('RGB')) / 255.0
            samples[lbl] = {
                'rgb32': rgb,
                'x32': tf_32(pil).unsqueeze(0),
                'x96': tf_96(pil).unsqueeze(0),
            }
            if len(samples) == len(TARGET_CLASSES):
                break
    return samples 
# build the comparison figure
def main(argv):
    device = torch.device('cpu')
    cnn, resnet, vit = load_models(device) 
    cam_cnn = GradCAM(cnn, cnn.conv3b) 
    cam_resnet = GradCAM(resnet, resnet.backbone.layer3[-1].conv2) 
    samples = get_target_samples()
    n = len(TARGET_CLASSES) 
    fig, axes = plt.subplots(n, 4, figsize=(12, 3.2 * n))
    if n == 1:
        axes = axes[np.newaxis, :] 
    col_titles = ['Input',
                  'Custom CNN\n(Grad-CAM)',
                  'ResNet18 + aug\n(Grad-CAM)',
                  'ViT\n(Attn. rollout)'] 
    for row, cls in enumerate(TARGET_CLASSES):
        s = samples[cls] 
        axes[row, 0].imshow(s['rgb32'])
        axes[row, 0].axis('off') 
        axes[row, 0].text(-0.1, 0.5, f'Class {cls}\n{CLASS_NAMES[cls]}',
                          transform=axes[row, 0].transAxes,
                          fontsize=11, ha='right', va='center') 
        heat = cam_cnn.compute(s['x32'].clone(), cls)
        axes[row, 1].imshow(s['rgb32'])
        axes[row, 1].imshow(heat, cmap='jet', alpha=0.45)
        axes[row, 1].axis('off') 
        heat = cam_resnet.compute(s['x96'].clone(), cls)
        rgb96 = np.asarray(
            Image.fromarray((s['rgb32'] * 255).astype(np.uint8))
                 .resize((96, 96))) / 255.0
        axes[row, 2].imshow(rgb96)
        axes[row, 2].imshow(heat, cmap='jet', alpha=0.45)
        axes[row, 2].axis('off') 
        with torch.no_grad():
            _, attn_maps = vit_forward_with_attn(vit, s['x32'].clone())
        roll = attention_rollout(attn_maps)
        side = int(np.sqrt(roll.size)) 
        heat_vit = roll.reshape(side, side)
        if heat_vit.max() > 0:
            heat_vit = heat_vit / heat_vit.max() 
        up_factor = 32 // side
        heat_vit = np.kron(heat_vit, np.ones((up_factor, up_factor)))
        axes[row, 3].imshow(s['rgb32'])
        axes[row, 3].imshow(heat_vit, cmap='jet', alpha=0.45)
        axes[row, 3].axis('off') 
        if row == 0:
            for col, t in enumerate(col_titles):
                axes[0, col].set_title(t, fontsize=11) 
    fig.suptitle('Where each model looks on universally-hard classes',
                 fontsize=13, y=0.995)
    plt.tight_layout()
    plt.savefig('gradcam_comparison.png', dpi=150, bbox_inches='tight')
    plt.show()
    print('Saved: gradcam_comparison.png') 
    cam_cnn.close()
    cam_resnet.close()
    return 
if __name__ == '__main__':
    main(sys.argv)


