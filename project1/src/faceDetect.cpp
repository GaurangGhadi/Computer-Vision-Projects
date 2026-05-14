/*
 * faceDetect.cpp
 * Gaurang Ghadi 
 * Jan 2026
 * CS 5330 Project 1 
 * face detection stuff
 */
#include "faceDetect.h"
using namespace cv;
using namespace std;
// detect faces using cascade
int detectFaces(Mat &src, vector<Rect> &faces, CascadeClassifier &cascade,
                double scale, int minN, Size minSz) {
    if(src.empty() || cascade.empty()) return -1;
    faces.clear();
    // convert to grey for detection
    Mat grey;
    if(src.channels() == 3)
        cvtColor(src, grey, COLOR_BGR2GRAY);
    else
        grey = src.clone();
    equalizeHist(grey, grey);
    // run the detector
    cascade.detectMultiScale(grey, faces, scale, minN, 0, minSz);
    return faces.size();
}
// draw boxes around faces
void drawFaces(Mat &src, const vector<Rect> &faces, Scalar col, int thick) {
    for(int i = 0; i < faces.size(); i++) {
        rectangle(src, faces[i], col, thick); 
        // add label 
        string lbl = "Face " + to_string(i + 1);
        int bl = 0;
        Size tsz = getTextSize(lbl, FONT_HERSHEY_SIMPLEX, 0.5, 1, &bl); 
        // label is visible 
        Point tp(faces[i].x, faces[i].y - 5);
        if(tp.y < tsz.height)
            tp.y = faces[i].y + faces[i].height + tsz.height + 5;
        putText(src, lbl, tp, FONT_HERSHEY_SIMPLEX, 0.5, col, 1);
    }
}
// detect and draw together
int detectAndDrawFaces(Mat &src, CascadeClassifier &cascade) {
    vector<Rect> faces;
    int n = detectFaces(src, faces, cascade);
    if(n > 0) drawFaces(src, faces);
    return n;
}
