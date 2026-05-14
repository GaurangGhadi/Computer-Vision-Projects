CS 5330 Project 1
Gaurang Ghadi
Jan 2026 
Video link: 
Vid1:[https://drive.google.com/file/d/1KU893zMrWVAjVNuEwfodEhkAc_Sb2cvf/view?usp=sharing]
Vid2:[https://drive.google.com/file/d/1l13VGk32lAn1DlC6-j7GgdOoDl1lPp8k/view?usp=sharing] 
Time travel days used: 1 
---

How to run:

compile vidDisplay:
g++ -std=c++17 -O2 -o vidDisplay vidDisplay.cpp filters.cpp faceDetect.cpp -I../include -I/opt/onnxruntime/include -L/opt/onnxruntime/lib -lonnxruntime `pkg-config --cflags --libs opencv4` -Wl,-rpath,/opt/onnxruntime/lib

compile imgDisplay:
g++ -std=c++17 -O2 -o imgDisplay imgDisplay.cpp `pkg-config --cflags --libs opencv4`

run from the bin folder:
./vidDisplay
./imgDisplay <image_path>

---

Keys:
c = color
g = greyscale (opencv)
h = greyscale (custom)
p = sepia
b = blur (slow)
n = blur (fast)
x = sobel x
y = sobel y
m = magnitude
l = blur+quantize
f = face detection
d = depth
t = face + depth
e = emboss
i = negative
+/- = brightness
k = bokeh effect
o = fog effect
r = record video
s = save screenshot
q = quit

---

Extensions:

1) Bokeh effect
   blurs the background while keeping foreground sharp
   uses depth map to figure out whats in front vs behind
   like portrait mode on phones
   press k to use

2) Fog effect  
   adds fog that gets stronger further away
   uses depth to know how much fog to add per pixel
   press o to use

3) Video recording
   records video with whatever effect is currently on
   shows red REC indicator
   press r to start/stop

---

Notes:
- the DA2 model file (model_fp16.onnx) for depth stuff to work
- haarcascade file for face detection
- both should be in data/ folder
- onnx runtime needs to be installed
