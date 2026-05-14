# Makefile for CS 5330 Project 1 - Real-time Video Filtering
# Author: Gaurang
# Date: January 2026

# Compiler settings
CC = g++
CFLAGS = -std=c++17 -Wall -Wextra -O2

# OpenCV configuration
OPENCV_CFLAGS = $(shell pkg-config --cflags opencv4)
OPENCV_LIBS = $(shell pkg-config --libs opencv4)

# ONNX Runtime configuration
ONNX_DIR = /opt/onnxruntime
ONNX_CFLAGS = -I$(ONNX_DIR)/include
ONNX_LIBS = -L$(ONNX_DIR)/lib -lonnxruntime -Wl,-rpath,$(ONNX_DIR)/lib

# Directories
SRCDIR = .
INCDIR = ../include
BINDIR = ../bin
DATADIR = ../data

# Include paths
INCLUDES = -I$(INCDIR) $(OPENCV_CFLAGS) $(ONNX_CFLAGS)

# Libraries
LIBS = $(OPENCV_LIBS) $(ONNX_LIBS)

# Executables
VID_EXE = $(BINDIR)/vidDisplay
IMG_EXE = $(BINDIR)/imgDisplay
DA2_EXE = $(BINDIR)/da2-example

# Default target
all: dirs $(IMG_EXE) $(VID_EXE)

# Create directories
dirs:
	@mkdir -p $(BINDIR)

# Build imgDisplay (Task 1)
$(IMG_EXE): imgDisplay.cpp
	$(CC) $(CFLAGS) $(INCLUDES) $^ -o $@ $(OPENCV_LIBS)
	@echo "Built: $@"

# Build vidDisplay (Tasks 2-12)
$(VID_EXE): vidDisplay.cpp filters.cpp faceDetect.cpp
	$(CC) $(CFLAGS) $(INCLUDES) $^ -o $@ $(LIBS)
	@echo "Built: $@"

# Build DA2 example (for testing depth)
da2: dirs $(DA2_EXE)

$(DA2_EXE): da2-example.cpp
	$(CC) $(CFLAGS) $(INCLUDES) $^ -o $@ $(LIBS)
	@echo "Built: $@"

# Clean
clean:
	rm -f $(BINDIR)/*
	@echo "Cleaned"

# Run vidDisplay
run: $(VID_EXE)
	cd $(BINDIR) && ./vidDisplay

# Test DA2
test-da2: $(DA2_EXE)
	cd $(BINDIR) && ./da2-example $(DATADIR)/gull.jpeg $(DATADIR)/model_fp16.onnx

.PHONY: all dirs clean run da2 test-da2
