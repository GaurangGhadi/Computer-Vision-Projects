/*
 * filters.h
 * Gaurang Ghadi 
 * Jan 2026 
 * CS 5330 Project 1 
 * filter function headers
 */
#ifndef FILTERS_H
#define FILTERS_H
#include <opencv2/opencv.hpp> 
// greyscale using inverted red 
int greyscale(cv::Mat &src, cv::Mat &dst);
// sepia tone filter 
int sepia(cv::Mat &src, cv::Mat &dst); 
// 5x5 blur - naive version 
int blur5x5_1(cv::Mat &src, cv::Mat &dst); 
// 5x5 blur - fast separable version 
int blur5x5_2(cv::Mat &src, cv::Mat &dst); 
// sobel x filter - vertical 
int sobelX3x3(cv::Mat &src, cv::Mat3s &dst); 
// sobel y filter - horizontal 
int sobelY3x3(cv::Mat &src, cv::Mat3s &dst); 
// gradient magnitude  
int magnitude(cv::Mat3s &sx, cv::Mat3s &sy, cv::Mat &dst);
// blur then quantize 
int blurQuantize(cv::Mat &src, cv::Mat &dst, int levels); 
// emboss effect 
int emboss(cv::Mat &src, cv::Mat &dst); 
// negative/invert colors 
int negative(cv::Mat &src, cv::Mat &dst); 
// adjust brightness 
int adjustBrightness(cv::Mat &src, cv::Mat &dst, int val); 
#endif 

