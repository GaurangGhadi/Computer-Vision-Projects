/*
 * features.cpp (harris corners + ORB feature detection) 
 * CS 5330 Project 4 
 * Gaurang Ghadi 
 * March 2026 
 */ 
#include <iostream>
#include <vector>
#include <opencv2/opencv.hpp>
#include <opencv2/features2d.hpp>
using namespace std;
using namespace cv; 
int main(int argc, char *argv[]) {
    VideoCapture cap(0);
    if(!cap.isOpened()) { cerr << "can't open camera\n"; return -1; } 
    bool doHarris = true, doORB = false;
    int hThresh = 150, orbMax = 500;
    Mat frame, gray; 
    cout << "h=harris, o=orb, +/-=threshold, q=quit\n"; 
    while(true) {
        cap >> frame;
        if(frame.empty()) break;
        cvtColor(frame, gray, COLOR_BGR2GRAY); 
        if(doHarris) {
            Mat resp = Mat::zeros(frame.size(), CV_32FC1);
            cornerHarris(gray, resp, 2, 3, 0.04);
            Mat norm8;
            normalize(resp, resp, 0, 255, NORM_MINMAX, CV_32FC1);
            int cnt = 0;
            for(int r=0; r<resp.rows; r++)
                for(int c=0; c<resp.cols; c++)
                    if((int)resp.at<float>(r,c) > hThresh) { circle(frame, Point(c,r), 5, Scalar(0,0,255), 2); cnt++; }
            putText(frame, format("Harris: %d corners (thresh=%d)", cnt, hThresh), Point(10,30), FONT_HERSHEY_SIMPLEX, 0.6, Scalar(0,0,255), 2);
        } 
        if(doORB) {
            Ptr<ORB> orb = ORB::create(orbMax);
            vector<KeyPoint> kp;
            orb->detect(gray, kp);
            Mat tmp;
            drawKeypoints(frame, kp, tmp, Scalar(0,255,0), DrawMatchesFlags::DRAW_RICH_KEYPOINTS);
            tmp.copyTo(frame);
            putText(frame, format("ORB: %d features (max=%d)", (int)kp.size(), orbMax),
                    Point(10, doHarris?60:30), FONT_HERSHEY_SIMPLEX, 0.6, Scalar(0,255,0), 2);
        } 
        if(!doHarris && !doORB)
            putText(frame, "Press 'h' for Harris or 'o' for ORB", Point(10,30), FONT_HERSHEY_SIMPLEX, 0.7, Scalar(255,255,255), 2); 
        imshow("Feature Detection", frame);
        char key = (char)waitKey(10);
        if(key=='q' || key==27) break;
        if(key=='h') { doHarris=!doHarris; cout << "Harris: " << (doHarris?"ON":"OFF") << endl; }
        if(key=='o') { doORB=!doORB; cout << "ORB: " << (doORB?"ON":"OFF") << endl; }
        if(key=='+' || key=='=') { if(doHarris) hThresh=min(hThresh+10,255); if(doORB) orbMax=min(orbMax+100,5000); }
        if(key=='-') { if(doHarris) hThresh=max(hThresh-10,10); if(doORB) orbMax=max(orbMax-100,50); }
    }
    cap.release();
    destroyAllWindows();
    return 0;
} 