/*
 * pointcloud.cpp (3D point cloud) 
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
const int BW=9, BH=6; 
vector<Vec3f> makeWorldPts() {
    vector<Vec3f> pts;
    for(int r=0;r<BH;r++) for(int c=0;c<BW;c++) pts.push_back(Vec3f(c,-r,0));
    return pts;
} 
// projection matrix 
Mat getProjMat(Mat &cm, Mat &rv, Mat &tv) {
    Mat R; Rodrigues(rv, R);
    Mat Rt; hconcat(R, tv, Rt);
    return cm * Rt;
} 
// masking out board area to only get scene features 
Mat maskBoard(Mat &gray, vector<Point2f> &corners) {
    Mat mask = Mat::ones(gray.size(), CV_8U) * 255;
    vector<Point> pts;
    for(auto &c : corners) pts.push_back(Point((int)c.x,(int)c.y));
    vector<Point> hull; convexHull(pts, hull);
    fillConvexPoly(mask, hull, Scalar(0));
    dilate(mask==0, mask, getStructuringElement(MORPH_RECT, Size(30,30)));
    mask = 255 - mask;
    return mask;
} 
int main(int argc, char *argv[]) {
    string cf = argc>1 ? argv[1] : "calibration.yml";
    Mat camMat; vector<double> distC;
    FileStorage fs(cf, FileStorage::READ);
    if(!fs.isOpened()) { cerr << "Can't open " << cf << endl; return -1; }
    fs["camera_matrix"]>>camMat; fs["distortion_coefficients"]>>distC; fs.release(); 
    VideoCapture cap(0);
    if(!cap.isOpened()) { cerr << "Can't open camera\n"; return -1; } 
    Ptr<ORB> orb = ORB::create(3000);
    Ptr<BFMatcher> matcher = BFMatcher::create(NORM_HAMMING, false); 
    struct View { Mat gray, rv, tv, desc; vector<KeyPoint> kp; };
    vector<View> views;
    Mat frame, gray;
    vector<Vec3f> wpts = makeWorldPts(); 
    cout << "s=save view, t=triangulate, r=reset, q=quit\n"; 
    while(true) {
        cap >> frame; if(frame.empty()) break;
        cvtColor(frame, gray, COLOR_BGR2GRAY); 
        vector<Point2f> corners;
        bool found = findChessboardCorners(frame, Size(BW,BH), corners, CALIB_CB_ADAPTIVE_THRESH|CALIB_CB_FAST_CHECK);
        if(found) {
            cornerSubPix(gray, corners, Size(11,11), Size(-1,-1), TermCriteria(TermCriteria::EPS+TermCriteria::COUNT,30,0.001));
            drawChessboardCorners(frame, Size(BW,BH), corners, found);
        } 
        putText(frame, format("Views: %d | Board: %s", (int)views.size(), found?"YES":"NO"),
                Point(10,30), FONT_HERSHEY_SIMPLEX, 0.6, Scalar(255,255,255), 2);
        imshow("Point Cloud Capture", frame);
        char key = (char)waitKey(10);
        if(key=='q'||key==27) break; 
        if(key=='s' && found) {
            Mat rv, tv; solvePnP(wpts, corners, camMat, distC, rv, tv);
            Mat mask = maskBoard(gray, corners);
            View v; v.gray=gray.clone(); v.rv=rv.clone(); v.tv=tv.clone();
            orb->detectAndCompute(gray, mask, v.kp, v.desc);
            views.push_back(v);
            cout << "View " << views.size() << ": " << v.kp.size() << " features\n";
        } 
        if(key=='r') { views.clear(); cout << "Reset\n"; } 
        if(key=='t' && views.size()>=2) {
            cout << "Triangulating " << views.size() << " views...\n";
            vector<Point3f> cloud; vector<Vec3b> colors; 
            for(int i=0; i<(int)views.size()-1; i++) {
                View &v1=views[i], &v2=views[i+1];
                if(v1.desc.empty()||v2.desc.empty()) continue; 
                vector<vector<DMatch>> knn;
                matcher->knnMatch(v1.desc, v2.desc, knn, 2);
                vector<DMatch> good;
                for(auto &m : knn)
                    if(m.size()>=2 && m[0].distance<0.7f*m[1].distance) good.push_back(m[0]); 
                if((int)good.size()<8) { cout << "  Pair "<<i<<"-"<<i+1<<": too few\n"; continue; } 
                Mat P1=getProjMat(camMat,v1.rv,v1.tv), P2=getProjMat(camMat,v2.rv,v2.tv);
                vector<Point2f> p1, p2;
                for(auto &m : good) { p1.push_back(v1.kp[m.queryIdx].pt); p2.push_back(v2.kp[m.trainIdx].pt); } 
                Mat pts4D; P1.convertTo(P1,CV_64F); P2.convertTo(P2,CV_64F);
                triangulatePoints(P1, P2, p1, p2, pts4D); 
                int added=0;
                for(int j=0; j<pts4D.cols; j++) {
                    float w=(float)pts4D.at<double>(3,j);
                    if(fabs(w)<1e-6) continue;
                    float x=(float)(pts4D.at<double>(0,j)/w);
                    float y=(float)(pts4D.at<double>(1,j)/w);
                    float z=(float)(pts4D.at<double>(2,j)/w);
                    if(fabs(x)>50||fabs(y)>50||fabs(z)>50) continue;
                    cloud.push_back(Point3f(x,y,z));
                    int px=min(max((int)p1[j].x,0),v1.gray.cols-1);
                    int py=min(max((int)p1[j].y,0),v1.gray.rows-1);
                    uchar val=v1.gray.at<uchar>(py,px);
                    colors.push_back(Vec3b(val,val,val));
                    added++;
                }
                cout << "  Pair "<<i<<"-"<<i+1<<": "<<good.size()<<" matches -> "<<added<<" pts\n";
            } 
            cout << "Total: " << cloud.size() << " 3D points\n"; 
            if(!cloud.empty()) {
                int sz=600; float mg=30;
                Mat vizT=Mat::zeros(sz,sz,CV_8UC3), vizF=Mat::zeros(sz,sz,CV_8UC3);
                float mnX=1e9,mxX=-1e9,mnY=1e9,mxY=-1e9,mnZ=1e9,mxZ=-1e9;
                for(auto &p:cloud){mnX=min(mnX,p.x);mxX=max(mxX,p.x);mnY=min(mnY,p.y);mxY=max(mxY,p.y);mnZ=min(mnZ,p.z);mxZ=max(mxZ,p.z);}
                float rX=max(mxX-mnX,.1f),rY=max(mxY-mnY,.1f),rZ=max(mxZ-mnZ,.1f);
                float sXY=(sz-2*mg)/max(rX,rY), sXZ=(sz-2*mg)/max(rX,rZ); 
                for(int j=0;j<(int)cloud.size();j++) {
                    auto &p=cloud[j]; auto &co=colors[j];
                    int tx=(int)(mg+(p.x-mnX)*sXY), ty=(int)(mg+(p.y-mnY)*sXY);
                    if(tx>=0&&tx<sz&&ty>=0&&ty<sz) circle(vizT,Point(tx,ty),3,Scalar(co[0],co[1],co[2]),-1);
                    int fx=(int)(mg+(p.x-mnX)*sXZ), fz=(int)(sz-mg-(p.z-mnZ)*sXZ);
                    if(fx>=0&&fx<sz&&fz>=0&&fz<sz) circle(vizF,Point(fx,fz),3,Scalar(co[0],co[1],co[2]),-1);
                }
                putText(vizT,"Top-down (X vs Y)",Point(10,20),FONT_HERSHEY_SIMPLEX,0.5,Scalar(200,200,200),1);
                putText(vizF,"Front (X vs Z)",Point(10,20),FONT_HERSHEY_SIMPLEX,0.5,Scalar(200,200,200),1);
                imshow("Point Cloud - Top Down",vizT); imshow("Point Cloud - Front",vizF);
                imwrite("pointcloud_top.png",vizT); imwrite("pointcloud_front.png",vizF);
                cout << "Saved point cloud images\n";
            }
        }
    }
    cap.release(); destroyAllWindows();
    return 0;
}
