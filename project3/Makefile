# Makefile for Project 3 - 2D Object Recognition
# CS 5330
# Run from project root: make all

CXX = g++
CXXFLAGS = -std=c++17 -O2 -Wall -Iinclude
LDFLAGS = $(shell pkg-config --cflags --libs opencv4)

SRC = src/main.cpp src/objRecog.cpp
BIN = bin/objRecog

all: $(BIN)

$(BIN): $(SRC)
	@mkdir -p bin
	$(CXX) $(CXXFLAGS) -o $@ $^ $(LDFLAGS)

clean:
	rm -f $(BIN)

.PHONY: all clean
