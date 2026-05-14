Name: Gaurang Ghadi
Feb 2026 

Video Links: [https://drive.google.com/file/d/14Qv_dWg35XHSClY0oGlYFGmnY5vgsyeL/view?usp=sharing] 
Time travel days used: 0 
CS 5330 - Pattern Recognition and Computer Vision
Northeastern University


Operating System: Linux (Ubuntu)
IDE: VS Code
Compiler: g++ with C++17

Instructions to compile and run:
  cd ~/Computer\ Vision/project3/
  make all
  ./bin/objRecog

Controls:
  t - threshold view
  m - morphological view
  r - region map view
  f - features overlay
  n - train (save object to DB)
  c - classify toggle
  x - cycle classifier (NN / KNN / Cosine)
  d - DNN embedding toggle
  g - matchShapes toggle
  e - eval mode on/off
  v - verify prediction (in eval mode)
  p - 2D embedding plot
  s - screenshot
  q - quit

Dependencies:
  - OpenCV 4.x (with dnn module)
  - C++17
  - ResNet18 ONNX model (resnet18-v2-7.onnx in data/ folder)

Files:
  src/main.cpp 
  src/objRecog.cpp 
  include/objRecog.h 

Objects used (10):
  1. Orange can
  2. Book
  3. Wallet
  4. Pen
  5. Glove
  6. Bag
  7. Bottle
  8. Sunscreen
  9. Phone
  10. Chocolates

Extensions:
  1. Multiple object recognition: place 2-3 objects in view 
  2. KNN classifier: press x for KNN  
  3. Cosine similarity distance: press x for Cosine  
  4. DNN: press d for DNN 
  5. OpenCV matchShapes: press g for matchShapes 
  6. Thresholding from scratch: press t to see output 
  7. Morphological filtering from scratch: press m to see output 
  8. Unknown object detection: hold object not in DB 
  9. 2D embedding PCA plot: press p 
  10. 10 objects in DB: all trained in object_db.csv 
  
