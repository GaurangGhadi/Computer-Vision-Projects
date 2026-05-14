/*
 * calibar.cpp (Camera calibration + AR overlay)  
 * CS 5330 Project 4 
 * Gaurang Ghadi 
 * March 2026 
 */ 
#include <iostream>
#include <fstream>
#include <vector>
#include <opencv2/opencv.hpp>
using namespace std;
using namespace cv; 
const int BW = 9, BH = 6;
const Size boardSz(BW, BH); 
// 3d world pts for the board 
vector<Vec3f> makeWorldPts() {
    vector<Vec3f> pts;
    for(int r=0; r<BH; r++)
        for(int c=0; c<BW; c++)
            pts.push_back(Vec3f(c, -r, 0));
    return pts;
} 
// project 3d axes 
void drawAxes(Mat &f, Mat &rv, Mat &tv, Mat &cm, vector<double> &dc) {
    vector<Vec3f> ax = {Vec3f(0,0,0), Vec3f(3,0,0), Vec3f(0,-3,0), Vec3f(0,0,3)};
    vector<Point2f> ip;
    projectPoints(ax, rv, tv, cm, dc, ip);
    Point o((int)ip[0].x, (int)ip[0].y);
    arrowedLine(f, o, Point((int)ip[1].x,(int)ip[1].y), Scalar(0,0,255), 3);  // X red
    arrowedLine(f, o, Point((int)ip[2].x,(int)ip[2].y), Scalar(0,255,0), 3);  // Y green
    arrowedLine(f, o, Point((int)ip[3].x,(int)ip[3].y), Scalar(255,0,0), 3);  // Z blue
}
// project the 4 outside corners 
void drawOutsideCorners(Mat &f, Mat &rv, Mat &tv, Mat &cm, vector<double> &dc) {
    vector<Vec3f> c3d = {Vec3f(0,0,0), Vec3f(BW-1,0,0), Vec3f(BW-1,-(BH-1),0), Vec3f(0,-(BH-1),0)};
    vector<Point2f> ip;
    projectPoints(c3d, rv, tv, cm, dc, ip);
    for(int i=0; i<4; i++) {
        circle(f, Point((int)ip[i].x,(int)ip[i].y), 8, Scalar(0,255,255), -1);
        line(f, Point((int)ip[i].x,(int)ip[i].y),
             Point((int)ip[(i+1)%4].x,(int)ip[(i+1)%4].y), Scalar(0,255,255), 2);
    }
}
// hide the checkerboard 
void hideBoard(Mat &f, Mat &rv, Mat &tv, Mat &cm, vector<double> &dc) { 
    vector<Vec3f> edge = {Vec3f(-1,1,0), Vec3f(BW,1,0), Vec3f(BW,-BH,0), Vec3f(-1,-BH,0)};
    vector<Point2f> e2d;
    projectPoints(edge, rv, tv, cm, dc, e2d);
    vector<Point> poly;
    for(auto &p : e2d) poly.push_back(Point((int)p.x,(int)p.y));
    fillConvexPoly(f, poly, Scalar(60,140,50)); 
    Scalar gc(70,160,60);
    for(int r=-1; r<=BH; r++) {
        vector<Vec3f> rl = {Vec3f(-1,-(float)r,0), Vec3f(BW,-(float)r,0)};
        vector<Point2f> r2;
        projectPoints(rl, rv, tv, cm, dc, r2);
        line(f, Point((int)r2[0].x,(int)r2[0].y), Point((int)r2[1].x,(int)r2[1].y), gc, 1);
    }
    for(int c=-1; c<=BW; c++) {
        vector<Vec3f> cl = {Vec3f((float)c,1,0), Vec3f((float)c,-BH,0)};
        vector<Point2f> c2;
        projectPoints(cl, rv, tv, cm, dc, c2);
        line(f, Point((int)c2[0].x,(int)c2[0].y), Point((int)c2[1].x,(int)c2[1].y), gc, 1);
    }
}
// wireframe house - walls, roof, door, windows, chimney
void drawHouse(Mat &f, Mat &rv, Mat &tv, Mat &cm, vector<double> &dc) {
    float x1=1, y1=-1, x2=7, y2=-4, bz=0, rz=3, pz=5; 
    float mx=(x1+x2)/2; 
    Vec3f b0(x1,y1,bz), b1(x2,y1,bz), b2(x2,y2,bz), b3(x1,y2,bz);
    Vec3f t0(x1,y1,rz), t1(x2,y1,rz), t2(x2,y2,rz), t3(x1,y2,rz);
    Vec3f p0(mx,y1,pz), p1(mx,y2,pz); 
    float dl=3.5, dr=4.5;
    Vec3f d0(dl,y1,bz), d1(dr,y1,bz), d2(dr,y1,1.8f), d3(dl,y1,1.8f); 
    float wl=2, wr=3, wb=1.5, wt=2.5;
    Vec3f w0(wl,y1,wb), w1(wr,y1,wb), w2(wr,y1,wt), w3(wl,y1,wt); 
    float wl2=5, wr2=6;
    Vec3f w4(wl2,y1,wb), w5(wr2,y1,wb), w6(wr2,y1,wt), w7(wl2,y1,wt); 
    Vec3f ch0(5.5,y2+.5,rz), ch1(6.5,y2+.5,rz), ch2(6.5,y2+.5,pz-.3), ch3(5.5,y2+.5,pz-.3);
    Vec3f ch4(5.5,y2+1.5,rz), ch5(6.5,y2+1.5,rz), ch6(6.5,y2+1.5,pz-.3), ch7(5.5,y2+1.5,pz-.3); 
    struct L { Vec3f a, b; Scalar c; int t; };
    vector<L> lines; 
    Scalar yel(0,255,255), grn(0,200,0), red(0,0,255), cyn(255,255,0), blu(255,100,0), mag(255,0,255); 
    lines.push_back({b0,b1,yel,2}); lines.push_back({b1,b2,yel,2});
    lines.push_back({b2,b3,yel,2}); lines.push_back({b3,b0,yel,2}); 
    lines.push_back({b0,t0,grn,2}); lines.push_back({b1,t1,grn,2});
    lines.push_back({b2,t2,grn,2}); lines.push_back({b3,t3,grn,2}); 
    lines.push_back({t0,t1,grn,2}); lines.push_back({t1,t2,grn,2});
    lines.push_back({t2,t3,grn,2}); lines.push_back({t3,t0,grn,2}); 
    lines.push_back({t0,p0,red,3}); lines.push_back({t1,p0,red,3});
    lines.push_back({t2,p1,red,3}); lines.push_back({t3,p1,red,3});
    lines.push_back({p0,p1,red,3}); 
    lines.push_back({d0,d1,cyn,2}); lines.push_back({d1,d2,cyn,2});
    lines.push_back({d2,d3,cyn,2}); lines.push_back({d3,d0,cyn,2}); 
    lines.push_back({w0,w1,blu,2}); lines.push_back({w1,w2,blu,2});
    lines.push_back({w2,w3,blu,2}); lines.push_back({w3,w0,blu,2});
    lines.push_back({Vec3f(2.5,y1,wb), Vec3f(2.5,y1,wt), blu, 1});
    lines.push_back({Vec3f(wl,y1,2), Vec3f(wr,y1,2), blu, 1}); 
    lines.push_back({w4,w5,blu,2}); lines.push_back({w5,w6,blu,2});
    lines.push_back({w6,w7,blu,2}); lines.push_back({w7,w4,blu,2});
    lines.push_back({Vec3f(5.5,y1,wb), Vec3f(5.5,y1,wt), blu, 1});
    lines.push_back({Vec3f(wl2,y1,2), Vec3f(wr2,y1,2), blu, 1}); 
    lines.push_back({ch0,ch1,mag,2}); lines.push_back({ch1,ch2,mag,2});
    lines.push_back({ch2,ch3,mag,2}); lines.push_back({ch3,ch0,mag,2});
    lines.push_back({ch4,ch5,mag,2}); lines.push_back({ch5,ch6,mag,2});
    lines.push_back({ch6,ch7,mag,2}); lines.push_back({ch7,ch4,mag,2});
    lines.push_back({ch0,ch4,mag,2}); lines.push_back({ch1,ch5,mag,2});
    lines.push_back({ch2,ch6,mag,2}); lines.push_back({ch3,ch7,mag,2}); 
    // project and draw everything
    for(auto &ln : lines) {
        vector<Vec3f> p3 = {ln.a, ln.b};
        vector<Point2f> p2;
        projectPoints(p3, rv, tv, cm, dc, p2);
        line(f, Point((int)p2[0].x,(int)p2[0].y), Point((int)p2[1].x,(int)p2[1].y), ln.c, ln.t);
    }
} 
// save/load calibration
void saveCal(const Mat &cm, const vector<double> &dc, const string &fn) {
    FileStorage fs(fn, FileStorage::WRITE);
    fs << "camera_matrix" << cm << "distortion_coefficients" << dc;
    fs.release();
    cout << "Calibration saved to " << fn << endl;
}
bool loadCal(Mat &cm, vector<double> &dc, const string &fn) {
    FileStorage fs(fn, FileStorage::READ);
    if(!fs.isOpened()) { cout << "Couldn't open " << fn << endl; return false; }
    fs["camera_matrix"] >> cm;
    fs["distortion_coefficients"] >> dc;
    fs.release();
    cout << "Loaded from " << fn << endl;
    cout << "Camera Matrix:\n" << cm << endl;
    cout << "Distortion: [";
    for(int i=0; i<(int)dc.size(); i++) { if(i) cout << ", "; cout << dc[i]; }
    cout << "]" << endl;
    return true;
}
int main(int argc, char *argv[]) {
    VideoCapture cap;
    bool isStatic = false;
    Mat staticFrame;
    // image/video files 
    if(argc > 1) {
        string inp = argv[1];
        staticFrame = imread(inp);
        if(!staticFrame.empty()) {
            isStatic = true;
            cout << "Loaded image: " << inp << endl;
        } else {
            cap.open(inp);
            if(!cap.isOpened()) { cerr << "Can't open " << inp << endl; return -1; }
            cout << "Opened video: " << inp << endl;
        }
    } else {
        cap.open(0);
        if(!cap.isOpened()) { cerr << "Can't open camera" << endl; return -1; }
    }
    vector<vector<Vec3f>> point_list;
    vector<vector<Point2f>> corner_list;
    Mat camMat;
    vector<double> distC;
    bool calibrated = false;
    bool showAxes = false, showVirt = false, hideTarget = false;
    vector<Point2f> lastCorners;
    bool lastFound = false;
    Mat frame, gray;
    int imgCnt = 0; 
    cout << "Keys: s=save, c=calibrate, w=write, l=load, p=axes, v=object, t=hide, q=quit\n"; 
    while(true) {
        if(isStatic) frame = staticFrame.clone();
        else { cap >> frame; if(frame.empty()) break; } 
        cvtColor(frame, gray, COLOR_BGR2GRAY); 
        vector<Point2f> corner_set;
        bool found = findChessboardCorners(frame, boardSz, corner_set,
                        CALIB_CB_ADAPTIVE_THRESH | CALIB_CB_FAST_CHECK | CALIB_CB_NORMALIZE_IMAGE); 
        if(found) {
            cornerSubPix(gray, corner_set, Size(11,11), Size(-1,-1),
                         TermCriteria(TermCriteria::EPS + TermCriteria::COUNT, 30, 0.001));
            drawChessboardCorners(frame, boardSz, corner_set, found);
            cout << "Corners found: " << corner_set.size()
                 << " | First corner: (" << corner_set[0].x << ", " << corner_set[0].y << ")" << endl;

            lastCorners = corner_set;
            lastFound = true; 
            if(calibrated) {
                vector<Vec3f> wpts = makeWorldPts();
                Mat rv, tv;
                solvePnP(wpts, corner_set, camMat, distC, rv, tv); 
                string rs = format("R: [%.2f, %.2f, %.2f]", rv.at<double>(0), rv.at<double>(1), rv.at<double>(2));
                string ts = format("T: [%.2f, %.2f, %.2f]", tv.at<double>(0), tv.at<double>(1), tv.at<double>(2));
                putText(frame, rs, Point(10,30), FONT_HERSHEY_SIMPLEX, 0.6, Scalar(255,255,255), 2);
                putText(frame, ts, Point(10,60), FONT_HERSHEY_SIMPLEX, 0.6, Scalar(255,255,255), 2);
                cout << rs << " | " << ts << endl; 
                if(hideTarget) hideBoard(frame, rv, tv, camMat, distC);
                if(showAxes) { drawAxes(frame, rv, tv, camMat, distC); drawOutsideCorners(frame, rv, tv, camMat, distC); }
                if(showVirt) drawHouse(frame, rv, tv, camMat, distC);
            } 
            string info = format("Corners: %d | First: (%.1f, %.1f)", (int)corner_set.size(), corner_set[0].x, corner_set[0].y);
            putText(frame, info, Point(10, frame.rows-20), FONT_HERSHEY_SIMPLEX, 0.5, Scalar(0,255,0), 1);
        } 
        string ci = format("Cal frames: %d | Calibrated: %s", (int)corner_list.size(), calibrated?"YES":"NO");
        putText(frame, ci, Point(10, frame.rows-45), FONT_HERSHEY_SIMPLEX, 0.5, Scalar(200,200,200), 1); 
        imshow("Calibration & AR", frame);
        char key = (char)waitKey(isStatic ? 0 : 10);
        if(key == 'q' || key == 27) break; 
        if(key == 's') {
            if(lastFound) {
                corner_list.push_back(lastCorners);
                point_list.push_back(makeWorldPts());
                imgCnt++;
                cout << "Saved frame #" << imgCnt << " (" << lastCorners.size() << " corners)" << endl;
                Mat cp = frame.clone();
                drawChessboardCorners(cp, boardSz, lastCorners, true);
                imwrite("cal_image_" + to_string(imgCnt) + ".png", cp);
            } else cout << "No corners found, can't save." << endl;
        } 
        if(key == 'c') {
            if(corner_list.size() < 5) { cout << "Need 5+ frames, have " << corner_list.size() << endl; continue; } 
            camMat = Mat::eye(3, 3, CV_64FC1);
            camMat.at<double>(0,2) = frame.cols / 2.0;
            camMat.at<double>(1,2) = frame.rows / 2.0;
            cout << "\nBEFORE:\n" << camMat << endl; 
            distC.clear();
            cout << "Distortion: empty (no radial distortion)\n"; 
            vector<Mat> rvs, tvs;
            double err = calibrateCamera(point_list, corner_list, frame.size(),
                                         camMat, distC, rvs, tvs, CALIB_FIX_ASPECT_RATIO);
            calibrated = true; 
            cout << "\nAFTER:\n" << camMat << endl;
            cout << "Distortion: [";
            for(int i=0; i<(int)distC.size(); i++) { if(i) cout << ", "; cout << distC[i]; }
            cout << "]\nRe-projection error: " << err << " pixels\n"; 
            for(int i=0; i<(int)rvs.size(); i++) {
                vector<Point2f> rep;
                projectPoints(point_list[i], rvs[i], tvs[i], camMat, distC, rep);
                cout << "  Frame " << i+1 << " error: " << norm(corner_list[i], rep, NORM_L2)/rep.size() << endl;
            }
        } 
        if(key == 'w') { if(calibrated) saveCal(camMat, distC, "calibration.yml"); else cout << "Not calibrated!\n"; }
        if(key == 'l') { if(loadCal(camMat, distC, "calibration.yml")) calibrated = true; }
        if(key == 'p') { showAxes = !showAxes; cout << "Axes: " << (showAxes?"ON":"OFF") << endl; }
        if(key == 'v') { showVirt = !showVirt; cout << "Object: " << (showVirt?"ON":"OFF") << endl; }
        if(key == 't') { hideTarget = !hideTarget; cout << "Hide: " << (hideTarget?"ON":"OFF") << endl; }
    } 
    if(cap.isOpened()) cap.release();
    destroyAllWindows();
    return 0;
}
