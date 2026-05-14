/*
 * objRecog.cpp 
 * CS 5330 Project 3 
 * Gaurang Ghadi 
 * Feb 2026 
 */
#include "objRecog.h"
#include <iostream>
#include <fstream>
#include <sstream>
#include <cmath>
#include <algorithm>
#include <numeric>
using namespace cv;
using namespace std;
//TASK 1: THRESHOLDING (from scratch) 
static inline uchar clamp255(int v) { return (uchar)(v < 0 ? 0 : (v > 255 ? 255 : v)); }
// manual bgr to hsv 
static void myBGR2HSV(uchar b, uchar g, uchar r, uchar &h, uchar &s, uchar &v) {
    float bf = b/255.0f, gf = g/255.0f, rf = r/255.0f;
    float mx = max({rf, gf, bf});
    float mn = min({rf, gf, bf});
    float diff = mx - mn;
    v = (uchar)(mx * 255);
    s = (mx < 0.001f) ? 0 : (uchar)((diff/mx) * 255);
    float hf = 0;
    if (diff < 0.001f) hf = 0;
    else if (mx == rf) hf = 60.0f * fmod((gf-bf)/diff, 6.0f);
    else if (mx == gf) hf = 60.0f * ((bf-rf)/diff + 2.0f);
    else hf = 60.0f * ((rf-gf)/diff + 4.0f);
    if (hf < 0) hf += 360.0f;
    h = (uchar)(hf / 2.0f);
}
int thresholdImage(Mat &src, Mat &dst) {
    int rows = src.rows, cols = src.cols;
    // manual 7x7 box blur 
    Mat blurred = src.clone();
    int kh = 3;
    for (int i = kh; i < rows-kh; i++) {
        for (int j = kh; j < cols-kh; j++) {
            int sb = 0, sg = 0, sr = 0, cnt = 0;
            for (int di = -kh; di <= kh; di++) {
                for (int dj = -kh; dj <= kh; dj++) {
                    Vec3b px = src.at<Vec3b>(i+di, j+dj);
                    sb += px[0]; sg += px[1]; sr += px[2]; cnt++;
                }
            }
            blurred.at<Vec3b>(i,j) = Vec3b(clamp255(sb/cnt), clamp255(sg/cnt), clamp255(sr/cnt));
        }
    }
    // compute score for each pixel
    vector<float> samples;
    for (int i = 0; i < rows; i += 4) {
        for (int j = 0; j < cols; j += 4) {
            Vec3b px = blurred.at<Vec3b>(i,j);
            uchar h,s,v; myBGR2HSV(px[0], px[1], px[2], h, s, v);
            samples.push_back((255.0f - s) * 0.4f + v * 0.6f);
        }
    }
    // isodata 
    float m1 = 80, m2 = 200;
    for (int it = 0; it < 15; it++) {
        float s1=0, s2=0; int c1=0, c2=0;
        for (float s : samples) {
            if (abs(s-m1) < abs(s-m2)) { s1 += s; c1++; }
            else { s2 += s; c2++; }
        }
        if (c1 > 0) m1 = s1/c1;
        if (c2 > 0) m2 = s2/c2;
    }
    float thr = (m1 + m2) / 2.0f;
    // threshold 
    dst = Mat::zeros(rows, cols, CV_8UC1);
    for (int i = 0; i < rows; i++) {
        for (int j = 0; j < cols; j++) {
            Vec3b px = blurred.at<Vec3b>(i,j);
            uchar h,s,v; myBGR2HSV(px[0], px[1], px[2], h, s, v);
            if ((255.0f - s) * 0.4f + v * 0.6f < thr)
                dst.at<uchar>(i,j) = 255;
        }
    }
    return 0;
}
// TASK 2: MORPHOLOGICAL (from scratch) 
int erode_custom(Mat &src, Mat &dst, int ksize) {
    dst = Mat::zeros(src.size(), CV_8UC1);
    int h = ksize/2;
    for (int i = h; i < src.rows-h; i++) {
        for (int j = h; j < src.cols-h; j++) {
            bool all = true;
            for (int di = -h; di <= h && all; di++)
                for (int dj = -h; dj <= h && all; dj++)
                    if (src.at<uchar>(i+di, j+dj) == 0) all = false;
            if (all) dst.at<uchar>(i,j) = 255;
        }
    }
    return 0;
}
int dilate_custom(Mat &src, Mat &dst, int ksize) {
    dst = Mat::zeros(src.size(), CV_8UC1);
    int h = ksize/2;
    for (int i = h; i < src.rows-h; i++) {
        for (int j = h; j < src.cols-h; j++) {
            bool any = false;
            for (int di = -h; di <= h && !any; di++)
                for (int dj = -h; dj <= h && !any; dj++)
                    if (src.at<uchar>(i+di, j+dj) == 255) any = true;
            if (any) dst.at<uchar>(i,j) = 255;
        }
    }
    return 0;
}
// clean 
int morphClean(Mat &src, Mat &dst, int eSize, int dSize) {
    Mat t1, t2;
    erode_custom(src, t1, 2*eSize+1); 
    dilate_custom(t1, t2, 2*dSize+1); 
    dilate_custom(t2, t1, 2*dSize+1); 
    erode_custom(t1, dst, 2*eSize+1); 
    return 0;
}
// TASK 3: CONNECTED COMPONENTS 
int segmentRegions(Mat &binary, Mat &regionMap, Mat &stats, Mat &centroids, int minArea) {
    return connectedComponentsWithStats(binary, regionMap, stats, centroids, 8);
} 
int colorRegions(Mat &regionMap, Mat &display, int numLabels, vector<int> &validRegions) {
    vector<Vec3b> colors(numLabels);
    colors[0] = Vec3b(0,0,0);
    srand(42); 
    for (int i = 1; i < numLabels; i++)
        colors[i] = Vec3b(rand()%200+55, rand()%200+55, rand()%200+55); 
    vector<bool> ok(numLabels, false);
    for (int id : validRegions) if (id > 0 && id < numLabels) ok[id] = true; 
    display = Mat::zeros(regionMap.size(), CV_8UC3);
    for (int i = 0; i < regionMap.rows; i++)
        for (int j = 0; j < regionMap.cols; j++) {
            int l = regionMap.at<int>(i,j);
            if (l > 0 && l < numLabels && ok[l])
                display.at<Vec3b>(i,j) = colors[l];
        }
    return 0;
} 
// TASK 4: FEATURES 
int computeFeatures(Mat &regionMap, int regionID, Mat &stats, Mat &centroids, ObjectFeatures &feat) {
    Mat mask = (regionMap == regionID);
    Moments m = moments(mask, true);
    // centroid
    feat.centroid.x = (float)(m.m10 / m.m00);
    feat.centroid.y = (float)(m.m01 / m.m00);
    // orientation 
    double theta = 0.5 * atan2(2.0 * m.mu11, m.mu20 - m.mu02);
    feat.orientAngle = theta * 180.0 / CV_PI;
    // hu moments 
    double hu[7];
    HuMoments(m, hu);
    for (int i = 0; i < 7; i++)
        feat.huMoments[i] = (hu[i] == 0) ? 0 : -copysign(1.0, hu[i]) * log10(abs(hu[i]));
    vector<Point> pts;
    findNonZero(mask, pts);
    if (pts.size() > 5) feat.orientedBBox = minAreaRect(pts);
    double area = m.m00;
    double bboxA = feat.orientedBBox.size.width * feat.orientedBBox.size.height;
    feat.percentFilled = (bboxA > 0) ? area / bboxA : 0;
    double w = feat.orientedBBox.size.width, h = feat.orientedBBox.size.height;
    feat.bboxAspectRatio = (w > 0 && h > 0) ? ((w>h) ? w/h : h/w) : 1.0;
    double a = m.mu20/m.m00, b = m.mu11/m.m00, c = m.mu02/m.m00;
    double l1 = (a+c)/2.0 + sqrt(4*b*b + (a-c)*(a-c))/2.0;
    double l2 = (a+c)/2.0 - sqrt(4*b*b + (a-c)*(a-c))/2.0;
    feat.compactness = (l1 > 0) ? sqrt(1.0 - l2/l1) : 0;
    // axis endpoints for drawing
    double axLen = max(w, h) * 0.6;
    feat.axisStart = Point2f(feat.centroid.x - axLen*cos(theta), feat.centroid.y - axLen*sin(theta));
    feat.axisEnd = Point2f(feat.centroid.x + axLen*cos(theta), feat.centroid.y + axLen*sin(theta));
    return 0;
}
int drawFeatures(Mat &frame, ObjectFeatures &feat, const string &label) {
    // draw oriented bbox
    Point2f verts[4]; feat.orientedBBox.points(verts);
    for (int i = 0; i < 4; i++) line(frame, verts[i], verts[(i+1)%4], Scalar(0,255,0), 2); 
    line(frame, feat.axisStart, feat.axisEnd, Scalar(255,0,0), 2);
    circle(frame, feat.centroid, 5, Scalar(0,0,255), -1);
    // label
    if (!label.empty()) {
        int bl; Size ts = getTextSize(label, FONT_HERSHEY_SIMPLEX, 0.8, 2, &bl);
        Point tp(feat.centroid.x - ts.width/2, feat.centroid.y - 30);
        rectangle(frame, Point(tp.x-3, tp.y-ts.height-3), Point(tp.x+ts.width+3, tp.y+bl+3), Scalar(0,0,0), FILLED);
        putText(frame, label, tp, FONT_HERSHEY_SIMPLEX, 0.8, Scalar(0,255,255), 2);
    }
    return 0;
}
vector<double> featureVector(ObjectFeatures &f) {
    vector<double> fv;
    for (int i = 0; i < 7; i++) fv.push_back(f.huMoments[i]);
    fv.push_back(f.percentFilled);
    fv.push_back(f.bboxAspectRatio);
    fv.push_back(f.compactness);
    return fv; 
}
// TASK 5: TRAINING DB 
int loadDB(const string &file, vector<TrainingEntry> &db) {
    db.clear();
    ifstream f(file);
    if (!f.is_open()) { cout << "No DB found, starting fresh" << endl; return -1; }
    string line;
    while (getline(f, line)) {
        if (line.empty()) continue;
        stringstream ss(line);
        TrainingEntry e;
        getline(ss, e.label, ',');
        string v;
        while (getline(ss, v, ',')) e.features.push_back(stod(v));
        db.push_back(e);
    }
    cout << "Loaded " << db.size() << " entries from DB." << endl;
    return 0;
}
int saveDB(const string &file, vector<TrainingEntry> &db) {
    ofstream f(file);
    if (!f.is_open()) { cerr << "cant write to " << file << endl; return -1; }
    for (auto &e : db) {
        f << e.label;
        for (double v : e.features) f << "," << v;
        f << endl;
    }
    cout << "Saved " << db.size() << " entries to DB." << endl;
    return 0;
}
int addToDB(vector<TrainingEntry> &db, const string &label, vector<double> &features) {
    TrainingEntry e; e.label = label; e.features = features;
    db.push_back(e);
    return 0;
}
// TASK 6: CLASSIFICATION 
vector<double> computeStdDevs(vector<TrainingEntry> &db) {
    if (db.empty()) return {};
    int dim = db[0].features.size();
    vector<double> means(dim, 0), sds(dim, 0);
    for (auto &e : db) for (int i = 0; i < dim; i++) means[i] += e.features[i];
    for (int i = 0; i < dim; i++) means[i] /= db.size();
    for (auto &e : db) for (int i = 0; i < dim; i++) { double d = e.features[i]-means[i]; sds[i] += d*d; }
    for (int i = 0; i < dim; i++) { sds[i] = sqrt(sds[i]/db.size()); if (sds[i] < 1e-6) sds[i] = 1e-6; }
    return sds;
}
double scaledEuclidean(vector<double> &a, vector<double> &b, vector<double> &sd) {
    double d = 0;
    int n = min({a.size(), b.size(), sd.size()});
    for (int i = 0; i < n; i++) { double x = (a[i]-b[i])/sd[i]; d += x*x; }
    return sqrt(d);
}
string classifyNN(vector<double> &feat, vector<TrainingEntry> &db, vector<double> &sd, double &bestD) {
    string best = "unknown"; bestD = 1e9;
    for (auto &e : db) { double d = scaledEuclidean(feat, e.features, sd); if (d < bestD) { bestD = d; best = e.label; } }
    return best;
}
// knn 
string classifyKNN(vector<double> &feat, vector<TrainingEntry> &db, vector<double> &sd, int K) {
    if (db.empty()) return "unknown";
    vector<pair<double,string>> dists;
    for (auto &e : db) dists.push_back({scaledEuclidean(feat, e.features, sd), e.label});
    sort(dists.begin(), dists.end());
    map<string,int> votes;
    for (int i = 0; i < min(K,(int)dists.size()); i++) votes[dists[i].second]++;
    string best = "unknown"; int mx = 0;
    for (auto &v : votes) if (v.second > mx) { mx = v.second; best = v.first; }
    return best;
}
// cosine distance 
double cosineDistance(vector<double> &a, vector<double> &b, vector<double> &sd) {
    double dot = 0, na = 0, nb = 0;
    int n = min({a.size(), b.size(), sd.size()});
    for (int i = 0; i < n; i++) {
        double ai = a[i]/sd[i], bi = b[i]/sd[i];
        dot += ai*bi; na += ai*ai; nb += bi*bi;
    }
    if (na < 1e-9 || nb < 1e-9) return 1.0;
    return 1.0 - dot/(sqrt(na)*sqrt(nb));
}
string classifyCosine(vector<double> &feat, vector<TrainingEntry> &db, vector<double> &sd, double &bestD) {
    string best = "unknown"; bestD = 1e9;
    for (auto &e : db) { double d = cosineDistance(feat, e.features, sd); if (d < bestD) { bestD = d; best = e.label; } }
    return best;
}
// CONFUSION MATRIX 
void printConfusionMatrix(map<string, map<string, int>> &mat, vector<string> &labels) {
    printf("%-15s", "True\\Pred");
    for (auto &l : labels) printf("%-12s", l.c_str());
    printf("\n");
    for (auto &tl : labels) {
        printf("%-15s", tl.c_str());
        for (auto &pl : labels) printf("%-12d", mat[tl][pl]);
        printf("\n");
    }
}
// MATCHSHAPES 
string classifyMatchShapes(Mat &regionMap, int regionID, vector<ContourEntry> &cdb, double &bestD) {
    Mat mask = (regionMap == regionID);
    vector<vector<Point>> contours;
    findContours(mask.clone(), contours, RETR_EXTERNAL, CHAIN_APPROX_SIMPLE);
    if (contours.empty() || cdb.empty()) return "unknown";
    int big = 0;
    for (int i = 1; i < (int)contours.size(); i++)
        if (contourArea(contours[i]) > contourArea(contours[big])) big = i;
    string best = "unknown"; bestD = 1e9;
    for (auto &e : cdb) {
        double d = matchShapes(contours[big], e.contour, CONTOURS_MATCH_I2, 0);
        if (d < bestD) { bestD = d; best = e.label; }
    }
    return best;
}
// TASK 9: DNN EMBEDDING 
int preprocessForEmbedding(Mat &src, Mat &regionMap, int regionID,
                           ObjectFeatures &feat, Mat &output, int targetSize) {
    int cx = (int)feat.centroid.x, cy = (int)feat.centroid.y;
    double theta = feat.orientAngle * CV_PI / 180.0; 
    Mat mask = (regionMap == regionID);
    vector<Point> pts; findNonZero(mask, pts);
    if (pts.empty()) { output = Mat::zeros(targetSize, targetSize, CV_8UC3); return -1; }
    float cosT = cos(theta), sinT = sin(theta);
    float minE1=1e9, maxE1=-1e9, minE2=1e9, maxE2=-1e9;
    for (auto &pt : pts) {
        float dx = pt.x-cx, dy = pt.y-cy;
        float e1 = dx*cosT + dy*sinT;
        float e2 = -dx*sinT + dy*cosT;
        minE1 = min(minE1, e1); maxE1 = max(maxE1, e1);
        minE2 = min(minE2, e2); maxE2 = max(maxE2, e2);
    }
    Mat rotM = getRotationMatrix2D(Point2f(cx,cy), -theta*180.0/CV_PI, 1.0);
    int largest = (int)(1.414 * max(src.cols, src.rows));
    Mat rotated;
    warpAffine(src, rotated, rotM, Size(largest, largest), INTER_LINEAR, BORDER_CONSTANT, Scalar(255,255,255));
    int left = cx + (int)minE1, top = cy - (int)maxE2;
    int w = (int)maxE1 - (int)minE1, h = (int)maxE2 - (int)minE2;
    if (left < 0) { w += left; left = 0; }
    if (top < 0) { h += top; top = 0; }
    if (left+w >= rotated.cols) w = rotated.cols-1-left;
    if (top+h >= rotated.rows) h = rotated.rows-1-top;
    if (w <= 0 || h <= 0) { output = Mat::zeros(targetSize, targetSize, CV_8UC3); return -1; }
    resize(rotated(Rect(left, top, w, h)), output, Size(targetSize, targetSize));
    return 0;
}
// get embedding from resnet18 
int computeEmbedding(Mat &preprocessed, cv::dnn::Net &net, vector<float> &embedding) {
    Mat blob, resized;
    resize(preprocessed, resized, Size(224, 224));
    cv::dnn::blobFromImage(resized, blob, (1.0/255.0)*(1.0/0.226), Size(224,224),
                           Scalar(124, 116, 104), true, false, CV_32F);
    net.setInput(blob);
    Mat out = net.forward("resnetv22_flatten0_reshape0");
    embedding.clear();
    float *data = (float*)out.data;
    for (size_t i = 0; i < out.total(); i++) embedding.push_back(data[i]);
    return 0;
}
double ssdDistance(vector<float> &a, vector<float> &b) {
    double d = 0;
    for (size_t i = 0; i < min(a.size(), b.size()); i++) { double x = a[i]-b[i]; d += x*x; }
    return d;
}
string classifyEmbedding(vector<float> &emb, vector<pair<string, vector<float>>> &db, double &bestD) {
    string best = "unknown"; bestD = 1e9;
    for (auto &e : db) { double d = ssdDistance(emb, e.second); if (d < bestD) { bestD = d; best = e.first; } }
    return best;
}
// 2D EMBEDDING PLOT  
void plotEmbeddings2D(vector<pair<string, vector<float>>> &embDB) {
    if (embDB.size() < 2) { cout << "need more embeddings" << endl; return; }
    int n = embDB.size(), dim = embDB[0].second.size(); 
    Mat data(n, dim, CV_32F);
    for (int i = 0; i < n; i++)
        for (int j = 0; j < dim; j++)
            data.at<float>(i,j) = embDB[i].second[j];
    PCA pca(data, Mat(), PCA::DATA_AS_ROW, 2);
    Mat proj; pca.project(data, proj); 
    float xmin=1e9, xmax=-1e9, ymin=1e9, ymax=-1e9;
    for (int i = 0; i < n; i++) {
        float x = proj.at<float>(i,0), y = proj.at<float>(i,1);
        xmin = min(xmin,x); xmax = max(xmax,x);
        ymin = min(ymin,y); ymax = max(ymax,y);
    }
    float rx = xmax-xmin, ry = ymax-ymin;
    if (rx < 1e-6) rx = 1; if (ry < 1e-6) ry = 1;
    xmin -= rx*0.1; xmax += rx*0.1; ymin -= ry*0.1; ymax += ry*0.1; 
    // draw the plot
    int pw = 600, ph = 500, mg = 50;
    Mat plot(ph+2*mg, pw+2*mg, CV_8UC3, Scalar(255,255,255));
    line(plot, Point(mg, ph+mg), Point(pw+mg, ph+mg), Scalar(0,0,0), 1);
    line(plot, Point(mg, mg), Point(mg, ph+mg), Scalar(0,0,0), 1);
    putText(plot, "PC1", Point(pw/2+mg, ph+mg+35), FONT_HERSHEY_SIMPLEX, 0.5, Scalar(0,0,0), 1);
    putText(plot, "PC2", Point(5, ph/2+mg), FONT_HERSHEY_SIMPLEX, 0.5, Scalar(0,0,0), 1);
    putText(plot, "Embedding 2D Projection (PCA)", Point(mg+50, 30), FONT_HERSHEY_SIMPLEX, 0.7, Scalar(0,0,0), 2); 
    map<string, Scalar> lcols;
    vector<Scalar> pal = {Scalar(255,0,0), Scalar(0,180,0), Scalar(0,0,255), Scalar(255,165,0),
                          Scalar(128,0,128), Scalar(0,200,200), Scalar(200,0,200), Scalar(100,100,255)};
    int ci = 0;
    for (auto &e : embDB)
        if (lcols.find(e.first) == lcols.end()) lcols[e.first] = pal[ci++ % pal.size()];
    for (int i = 0; i < n; i++) {
        int px = mg + (int)((proj.at<float>(i,0)-xmin)/(xmax-xmin)*pw);
        int py = mg + ph - (int)((proj.at<float>(i,1)-ymin)/(ymax-ymin)*ph);
        Scalar c = lcols[embDB[i].first];
        circle(plot, Point(px,py), 8, c, -1);
        circle(plot, Point(px,py), 8, Scalar(0,0,0), 1);
        putText(plot, embDB[i].first, Point(px+10, py+4), FONT_HERSHEY_SIMPLEX, 0.4, c, 1);
    } 
    int ly = mg+10;
    for (auto &lc : lcols) {
        circle(plot, Point(pw+mg-100, ly), 6, lc.second, -1);
        putText(plot, lc.first, Point(pw+mg-88, ly+4), FONT_HERSHEY_SIMPLEX, 0.4, lc.second, 1);
        ly += 20;
    } 
    imshow("Embedding 2D Plot", plot);
    imwrite("embedding_plot.png", plot);
    cout << "Embedding 2D plot saved to embedding_plot.png" << endl;
} 
