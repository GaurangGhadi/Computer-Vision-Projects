Name: Gaurang Ghadi 
March 2026 
Project 4: Calibration and Augmented Reality

Video link: [https://drive.google.com/file/d/1NSh_M3oXy09zRJvPdp9ngzA1SMBUUCQz/view?usp=sharing]  
Time travel days used: 0 
CS 5330 - Pattern Recognition and Computer Vision 
Northeastern University 

Build instructions:
  mkdir build
  cd build
  cmake ..
  make

Run calibration + AR (live camera):
  ./calibar

Run with a static image:
  ./calibar image.png

Run with a video file:
  ./calibar video.mp4

Run feature detection (Task 7):
  ./features

Run OpenGL shaded AR (extension):
  ./calibar_gl

Run ORB-based AR on any target (uber extension 2):
  ./orb_ar

Run 3D point cloud reconstruction (uber extension 1):
  ./pointcloud 

Files:
  src/calibar.cpp     - Tasks 1-6 (corner detection, calibration, pose, AR)
  src/features.cpp    - Task 7 (Harris corners and ORB features)
  src/calibar_gl.cpp  - Extension: OpenGL shaded 3D rendering
  src/orb_ar.cpp      - Uber Extension 2: ORB feature-based AR
  src/pointcloud.cpp  - Uber Extension 1: 3D point cloud from multi-view
  CMakeLists.txt      - Build configuration 

Notes: 
- Using standard 9x6 checkerboard pattern (not ArUco) 
- calibar.cpp handles Tasks 1-6 (corner detection, calibration, pose estimation, AR)
- features.cpp handles Task 7 (Harris corners and ORB features)
- calibar_gl.cpp handles OpenGL extension (shaded 3D rendering)
- orb_ar.cpp handles Uber Extension 2 (ORB feature-based AR on any flat target)
- pointcloud.cpp handles Uber Extension 1 (3D point cloud from multi-view triangulation)
- Calibration is saved/loaded as calibration.yml
- Extension: static image and video file support via command line argument
- Extension: hide checkerboard target (press 't' in calibar) 
- OpenGL extension requires freeglut3-dev (sudo apt install freeglut3-dev) 
