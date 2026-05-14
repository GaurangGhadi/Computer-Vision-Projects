/*
 * imgDisplay.cpp
 * Gaurang Ghadi 
 * Jan 2026
 * CS 5330 Project 1 
 * displays an image with gradient magnitude option
 */
#include <opencv2/opencv.hpp>
#include <iostream>
#include "filters.h"
using namespace std;
using namespace cv;
int main(int argc, char *argv[]) {
    if(argc < 2) {
        cout << "usage: ./imgDisplay <image>" << endl;
        return -1;
    }
    Mat img = imread(argv[1]);
    if(img.empty()) {
        cout << "cant read: " << argv[1] << endl;
        return -1;
    }
    cout << "loaded: " << img.cols << "x" << img.rows << endl;
    cout << "\nKeys:" << endl;
    cout << "  m - gradient magnitude" << endl;
    cout << "  c - original color" << endl;
    cout << "  s - save current view" << endl;
    cout << "  q - quit" << endl;
    namedWindow("Image", WINDOW_AUTOSIZE);
    Mat disp = img.clone();
    int saveNum = 0;
    bool showMag = false;
    while(true) {
        imshow("Image", disp);
        char k = waitKey(0);
        if(k == 'q') break;
        if(k == 's') {
            string fn = "output_" + to_string(saveNum++) + ".png";
            imwrite(fn, disp);
            cout << "saved " << fn << endl;
        }
        if(k == 'c') {
            disp = img.clone();
            showMag = false;
            cout << "showing original" << endl;
        }
        if(k == 'm') {
            // gradient magnitude using sobel
            Mat3s sx, sy;
            sobelX3x3(img, sx);
            sobelY3x3(img, sy);
            magnitude(sx, sy, disp);
            showMag = true;
            // calc avg energy
            double energy = 0;
            for(int i = 0; i < disp.rows; i++) {
                for(int j = 0; j < disp.cols; j++) {
                    uchar val = disp.at<Vec3b>(i,j)[0];
                    energy += val * val;
                }
            }
            energy /= (disp.rows * disp.cols);
            cout << "gradient magnitude - avg energy: " << energy << endl;
        }
    }
    destroyAllWindows();
    return 0;
}
