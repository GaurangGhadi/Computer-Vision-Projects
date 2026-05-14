Name: Gaurang Ghadi 
April 2026 
Final Project: Traffic Sign Recognition on GTSRB

Folder Link (data + trained models + all results): [https://drive.google.com/drive/folders/1vsD8SauIXI0UuJX1JLSccukU9j0emzvZ?usp=sharing]  
Presentation Video: [https://drive.google.com/file/d/1Ck2Fu7Fc692zs3M30OAhdwuedkvsOBC0/view?usp=sharing] 
Webcam Demo Video: [https://drive.google.com/file/d/1-mZJtq7ZigSk3efYrfC6ceHSFuDkTzke/view?usp=sharing]  

Time travel days used: 0
CS 5330 - Pattern Recognition and Computer Vision
Northeastern University

Project description:
  Build and compare three deep learning architectures for traffic sign classification on the German Traffic Sign Recognition Benchmark (GTSRB):
  a custom 3-block CNN, a pre-trained ResNet18 fine-tuned in two phases, and a Vision Transformer. Each model is trained with and without data augmentation (random rotation, translation,
  color jitter), giving six total experiments. The project also includes per-class analysis to identify which of the 43 sign types are hardest to classify, Grad-CAM and attention-rollout 
  visualizations that explain where each model looks when making predictions, and a live webcam demo that runs the custom CNN at real-time speeds on CPU. 

Run instructions:
  cd src/
  python3 explore_data.py                 # data exploration + plots
  python3 train_gtsrb.py                  # train custom CNN
  python3 train_gtsrb_aug.py              # train custom CNN with augmentation
  python3 train_resnet.py                 # train ResNet18 transfer learning
  python3 train_resnet_aug.py             # train ResNet18 TL with augmentation
  python3 train_vit.py                    # train Vision Transformer
  python3 train_vit_aug.py                # train ViT with augmentation
  python3 evaluate_all.py                 # evaluate all 6 models, CSVs + plots

Extensions:
  python3 explain_predictions.py          # Grad-CAM + attention rollout figure
  python3 webcam_demo.py                  # live webcam sign classification

Files:
  src/explore_data.py            - dataset exploration, class distribution, 43-class sample grid
  src/train_gtsrb.py             - custom 3-block CNN (CustomCNN class)
  src/train_gtsrb_aug.py         - custom CNN with data augmentation
  src/train_resnet.py            - ResNet18 transfer learning, 2-phase training
  src/train_resnet_aug.py        - ResNet18 TL with data augmentation
  src/train_vit.py               - Vision Transformer, 6 layers, 128-dim embed
  src/train_vit_aug.py           - ViT with data augmentation
  src/evaluate_all.py            - evaluate all 6 models, confusion matrices, per-class accuracy
  src/explain_predictions.py     - Extension A: Grad-CAM (CNN, ResNet) + attention rollout (ViT)
  src/webcam_demo.py             - Extension D: live webcam demo using custom CNN 
  
Notes:
- All code uses pytorch and torchvision
- GTSRB dataset downloads automatically via torchvision.datasets.GTSRB on first run
- All training was done on CPU (no GPU)
- Custom CNN: 309,963 params, 96.59% test accuracy, 7 min training
- Custom CNN + aug: 95.98% test accuracy, 10 min training
- ResNet18 TL: 11.2M params, 94.09% test accuracy, 14 min training
- ResNet18 TL + aug: 96.17% test accuracy, 19 min training (best ResNet run)
- Vision Transformer: 853,931 params, 89.39% test accuracy, 225 min training
- ViT + aug: 84.53% test accuracy, 249 min training
- Key finding: augmentation effect flips sign by architecture - neutral for CNN
  (-0.61%), strongly positive for ResNet (+2.08%), strongly negative for ViT (-4.86%)
- Universally hard classes across all models: Class 21 (Double Curve),
  Class 30 (Ice/Snow), Class 41 (End of No Passing)
- Extension A (Grad-CAM): CNN attends tightly to pictogram, ResNet attention
  is diffuse and sometimes off-sign, ViT attention is scattered - matches
  the diffuse error pattern in the ViT confusion matrix
- Extension D (webcam demo): 6/8 test signs classified correctly live, with
  the 2 failures (Pedestrians, Double Curve) matching the universally-hard
  classes flagged in the per-class analysis
- webcam_demo.py requires: pip install opencv-python
- Results saved to gtsrb_results.csv (overall), gtsrb_hardest_classes.csv
  (top-5 hardest per model), and gtsrb_results.json (structured, for
  automated comparison)
- Model checkpoints saved as gtsrb_{model}_model.pth, training times as
  gtsrb_{model}_time.txt
