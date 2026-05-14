# CS 5330 Project 4 
# Gaurang Ghadi 
# March 2026 
cmake_minimum_required(VERSION 3.10)
project(Project4_CalibrationAR) 
set(CMAKE_CXX_STANDARD 17) 
find_package(OpenCV REQUIRED)
include_directories(${OpenCV_INCLUDE_DIRS}) 
# Main calibration + AR 
add_executable(calibar src/calibar.cpp)
target_link_libraries(calibar ${OpenCV_LIBS}) 
# Feature detection 
add_executable(features src/features.cpp)
target_link_libraries(features ${OpenCV_LIBS}) 
# ORB-based AR 
add_executable(orb_ar src/orb_ar.cpp)
target_link_libraries(orb_ar ${OpenCV_LIBS}) 
# 3D Point Cloud 
add_executable(pointcloud src/pointcloud.cpp)
target_link_libraries(pointcloud ${OpenCV_LIBS}) 
# OpenGL AR extension 
find_package(OpenGL)
find_package(GLUT)
if(OpenGL_FOUND AND GLUT_FOUND)
    include_directories(${OPENGL_INCLUDE_DIRS} ${GLUT_INCLUDE_DIRS})
    add_executable(calibar_gl src/calibar_gl.cpp)
    target_link_libraries(calibar_gl ${OpenCV_LIBS} ${OPENGL_LIBRARIES} ${GLUT_LIBRARIES})
    message(STATUS "OpenGL found - building calibar_gl")
else()
    message(STATUS "OpenGL/GLUT not found - skipping calibar_gl (install freeglut3-dev)")
endif()
