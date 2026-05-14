/*
 * orb_ar.cpp (ORB-based AR)  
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
// draw wireframe pyramid on the target
void drawPyramid(Mat &f, Mat &rv, Mat &tv, Mat &cm, vector<double> &dc, float w, float h) {
    float hw=w/2, hh=h/2, pz=min(w,h)*0.6f;
    Vec3f b0(0,0,0), b1(w,0,0), b2(w,h,0), b3(0,h,0), pk(hw,hh,-pz); 
    struct L { Vec3f a,b; Scalar c; int t; };
    vector<L> lines;
    Scalar yel(0,255,255);
    lines.push_back({b0,b1,yel,2}); lines.push_back({b1,b2,yel,2});
    lines.push_back({b2,b3,yel,2}); lines.push_back({b3,b0,yel,2});
    lines.push_back({b0,pk,Scalar(0,0,255),3}); lines.push_back({b1,pk,Scalar(0,255,0),3});
    lines.push_back({b2,pk,Scalar(255,0,0),3}); lines.push_back({b3,pk,Scalar(255,0,255),3});
    lines.push_back({b0,b2,Scalar(200,200,200),1}); lines.push_back({b1,b3,Scalar(200,200,200),1});
    // axes
    float al=min(w,h)*0.3f;
    lines.push_back({Vec3f(0,0,0),Vec3f(al,0,0),Scalar(0,0,255),2});
    lines.push_back({Vec3f(0,0,0),Vec3f(0,al,0),Scalar(0,255,0),2});
    lines.push_back({Vec3f(0,0,0),Vec3f(0,0,-al),Scalar(255,0,0),2}); 
    for(auto &ln : lines) {
        vector<Vec3f> p3={ln.a,ln.b}; vector<Point2f> p2;
        projectPoints(p3, rv, tv, cm, dc, p2);
        line(f, Point((int)p2[0].x,(int)p2[0].y), Point((int)p2[1].x,(int)p2[1].y), ln.c, ln.t);
    }
} 
int main(int argc, char *argv[]) {
    string cf = argc>1 ? argv[1] : "calibration.yml";
    Mat camMat; vector<double> distC;
    FileStorage fs(cf, FileStorage::READ);
    if(!fs.isOpened()) { cerr << "Can't open " << cf << ". Run calibar first.\n"; return -1; }
    fs["camera_matrix"]>>camMat; fs["distortion_coefficients"]>>distC; fs.release(); 
    VideoCapture cap(0);
    if(!cap.isOpened()) { cerr << "Can't open camera\n"; return -1; } 
    Ptr<ORB> orb = ORB::create(2000);
    Ptr<BFMatcher> matcher = BFMatcher::create(NORM_HAMMING, false); 
    Mat refImg; vector<KeyPoint> refKP; Mat refDesc;
    bool hasRef = false;
    float refW=0, refH=0;
    bool showVirt=true, showMatch=false;
    Mat frame, gray; 
    cout << "r=capture ref, v=toggle object, m=toggle matches, q=quit\n"; 
    while(true) {
        cap >> frame; if(frame.empty()) break;
        cvtColor(frame, gray, COLOR_BGR2GRAY); 
        if(hasRef) {
            vector<KeyPoint> fkp; Mat fdesc;
            orb->detect(gray, fkp); orb->compute(gray, fkp, fdesc); 
            if(!fdesc.empty() && fdesc.rows > 10) {
                vector<vector<DMatch>> knn;
                matcher->knnMatch(refDesc, fdesc, knn, 2); 
                vector<DMatch> good;
                for(auto &m : knn)
                    if(m.size()>=2 && m[0].distance < 0.7f*m[1].distance)
                        good.push_back(m[0]); 
                putText(frame, format("Matches: %d good / %d total", (int)good.size(), (int)knn.size()),
                        Point(10,30), FONT_HERSHEY_SIMPLEX, 0.6, Scalar(255,255,255), 2); 
                if(showMatch && !good.empty()) {
                    Mat mi; drawMatches(refImg, refKP, frame, fkp, good, mi, Scalar::all(-1), Scalar::all(-1),
                                        vector<char>(), DrawMatchesFlags::NOT_DRAW_SINGLE_POINTS);
                    imshow("Matches", mi);
                } 
                if((int)good.size() >= 10) {
                    vector<Point3f> obj; vector<Point2f> img;
                    float sc = 10.0f / max(refW, refH);
                    for(auto &m : good) {
                        obj.push_back(Point3f(refKP[m.queryIdx].pt.x*sc, refKP[m.queryIdx].pt.y*sc, 0));
                        img.push_back(fkp[m.trainIdx].pt);
                    } 
                    Mat rv, tv; vector<int> inl;
                    bool ok = solvePnPRansac(obj, img, camMat, distC, rv, tv, false, 100, 8.0, 0.99, inl); 
                    if(ok && (int)inl.size() >= 8) {
                        putText(frame, format("Inliers: %d | Pose: OK", (int)inl.size()),
                                Point(10,60), FONT_HERSHEY_SIMPLEX, 0.6, Scalar(0,255,0), 2);
                        if(showVirt) drawPyramid(frame, rv, tv, camMat, distC, refW*sc, refH*sc);
                        putText(frame, format("R: [%.2f, %.2f, %.2f]", rv.at<double>(0),rv.at<double>(1),rv.at<double>(2)),
                                Point(10,frame.rows-45), FONT_HERSHEY_SIMPLEX, 0.5, Scalar(255,255,255), 1);
                        putText(frame, format("T: [%.2f, %.2f, %.2f]", tv.at<double>(0),tv.at<double>(1),tv.at<double>(2)),
                                Point(10,frame.rows-20), FONT_HERSHEY_SIMPLEX, 0.5, Scalar(255,255,255), 1);
                    } else putText(frame, "Pose: LOST", Point(10,60), FONT_HERSHEY_SIMPLEX, 0.6, Scalar(0,0,255), 2);
                } else putText(frame, "Not enough matches", Point(10,60), FONT_HERSHEY_SIMPLEX, 0.6, Scalar(0,0,255), 2);
            }
        } else putText(frame, "Press 'r' to capture reference", Point(10,30), FONT_HERSHEY_SIMPLEX, 0.7, Scalar(0,255,255), 2); 
        imshow("ORB AR", frame);
        char key = (char)waitKey(10);
        if(key=='q'||key==27) break; 
        if(key=='r') {
            refImg=frame.clone(); refW=refImg.cols; refH=refImg.rows;
            refKP.clear(); orb->detect(gray,refKP); orb->compute(gray,refKP,refDesc);
            hasRef=true;
            cout << "Ref captured: " << refKP.size() << " keypoints\n";
            Mat vis; drawKeypoints(refImg, refKP, vis, Scalar(0,255,0)); imshow("Reference Image", vis);
        }
        if(key=='v') { showVirt=!showVirt; cout << "Object: " << (showVirt?"ON":"OFF") << endl; }
        if(key=='m') { showMatch=!showMatch; if(!showMatch) destroyWindow("Matches"); }
    }
    cap.release(); destroyAllWindows();
    return 0;
}


