# Makefile for CBIR Project
# CS 5330 Project 2

CXX = g++
CXXFLAGS = -std=c++17 -Wall -O2 -I./include
OPENCV = `pkg-config --cflags --libs opencv4`

# if opencv4 not found, try opencv
ifeq ($(shell pkg-config --exists opencv4 && echo yes),)
	OPENCV = `pkg-config --cflags --libs opencv`
endif

SRCDIR = src
INCDIR = include

SOURCES = $(SRCDIR)/main.cpp $(SRCDIR)/cbir.cpp $(SRCDIR)/csv_util.cpp
GUI_SOURCES = $(SRCDIR)/gui.cpp $(SRCDIR)/cbir.cpp $(SRCDIR)/csv_util.cpp

all: cbir

cbir: $(SOURCES) $(INCDIR)/cbir.h $(INCDIR)/csv_util.h
	$(CXX) $(CXXFLAGS) -o cbir $(SOURCES) $(OPENCV)

gui: $(GUI_SOURCES) $(INCDIR)/cbir.h $(INCDIR)/csv_util.h
	$(CXX) $(CXXFLAGS) -o cbir_gui $(GUI_SOURCES) $(OPENCV)

clean:
	rm -f cbir cbir_gui *.o

.PHONY: all clean gui
