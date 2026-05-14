Name: Gaurang Ghadi 
April 2026 
Project 5: Recognition using Deep Networks

Folder Link (Handwritten - Numbers + Greek Letters + Greek_train + Extended_greek_train): [https://drive.google.com/drive/folders/1qMpGzNtPcyJqXcMDGYs0VNEazcAN5m1T?usp=sharing] 
Video Link: [https://drive.google.com/file/d/1O_nJ9SVF0Wl8fWIznfTnQW51Lty8Y2-s/view?usp=sharing]   
Time travel days used: 0 
CS 5330 - Pattern Recognition and Computer Vision 
Northeastern University 

Run instructions:
  cd src/
  python3 train_mnist.py
  python3 test_mnist.py ../data/handwritten/
  python3 examine_network.py
  python3 greek_letters.py ../data/custom_greek/
  python3 transformer_mnist.py
  python3 experiment.py

Extensions:
  python3 gabor_extension.py
  python3 enhanced_transformer.py
  python3 cifar10_extension.py
  python3 pretrained_extension.py
  python3 live_digit.py
  python3 greek_extended.py

Files:
  src/train_mnist.py           - Task 1: build, train, save CNN on MNIST
  src/test_mnist.py            - Task 1: test on test set + handwritten digits
  src/examine_network.py       - Task 2: analyze conv1 filters and effects
  src/greek_letters.py         - Task 3: transfer learning on greek letters
  src/transformer_mnist.py     - Task 4: vision transformer using professors template
  src/experiment.py            - Task 5: architecture experiment (50 runs, 12 dimensions)
  src/gabor_extension.py       - Extension: replace conv1 with Gabor filter bank
  src/enhanced_transformer.py  - Extension: conv embedding + attention pooling transformer
  src/cifar10_extension.py     - Extension: CIFAR-10 classification
  src/pretrained_extension.py  - Extension: pre-trained ResNet18 filter analysis
  src/live_digit.py            - Extension: live webcam digit recognition
  src/greek_extended.py        - Extension: more greek letters (6 classes instead of 3)

Notes:
- All code uses pytorch and torchvision
- Transformer uses the professors NetTransformer template with forward method completed
- Greek letter dataset should be in greek_train/ with alpha/ beta/ gamma/ subfolders
- Extended greek dataset adds delta/ epsilon/ zeta/ (9 images each, handwritten)
- greek_extended.py auto-detects number of classes from folder structure
- Handwritten digits in data/handwritten/ as 0.png through 9.png
- Custom greek letters in data/custom_greek/
- Experiment runs 50 configurations across all 12 suggested dimensions
- Gabor extension: 98.53% vs original 98.15% (Gabor wins by 0.38%)
- Enhanced transformer basically ties baseline (98.77% vs 98.79%)
- CIFAR-10 reaches 71.3% with simple CNN
- Extended greek letters: 87% accuracy with 6 classes and 54 training images
- Live digit recognition needs a webcam 
- pretrained_extension needs internet first time (downloads ResNet18 weights)
