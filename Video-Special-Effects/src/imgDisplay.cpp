/*
 * imgDisplay.cpp
 * Gaurang Ghadi 
 * Jan 2026
 * CS 5330 Project 1 
 * displays an image
 */
#include <opencv2/opencv.hpp>
#include <iostream>
using namespace std;
using namespace cv;
int main(int argc, char *argv[]) {
    // check for an image
    if(argc < 2) {
        cout << "usage: ./imgDisplay <image>" << endl;
        return -1;
    }
    // read the image
    Mat img = imread(argv[1]);
    if(img.empty()) {
        cout << "cant read: " << argv[1] << endl;
        return -1;
    }
    cout << "loaded: " << img.cols << "x" << img.rows << endl;
    namedWindow("Image", WINDOW_AUTOSIZE);
    imshow("Image", img);
    // wait for keys
    while(true) {
        char k = waitKey(0);
        if(k == 'q') break;
        if(k == 's') {
            imwrite("output.png", img);
            cout << "saved" << endl;
        }
    }
    destroyAllWindows();
    return 0;
}
