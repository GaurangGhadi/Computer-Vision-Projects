/*
 * faceDetect.h
 * Gaurang Ghadi 
 * Jan 2026 
 * CS 5330 Project 1 
 * face detection headers
 */
#ifndef FACEDETECT_H
#define FACEDETECT_H
#include <opencv2/opencv.hpp>
#include <vector>
// detects faces in image, returns number found 
int detectFaces(cv::Mat &src, std::vector<cv::Rect> &faces, cv::CascadeClassifier &cascade,
                double scale = 1.1, int minN = 3, cv::Size minSz = cv::Size(30, 30));
// draws boxes around faces 
void drawFaces(cv::Mat &src, const std::vector<cv::Rect> &faces,
               cv::Scalar col = cv::Scalar(0, 255, 0), int thick = 2);  
// detect and draw
int detectAndDrawFaces(cv::Mat &src, cv::CascadeClassifier &cascade); 
#endif 

