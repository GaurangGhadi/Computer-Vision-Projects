/*
 * main.cpp 
 * CS 5330 Project 3
 * Gaurang Ghadi 
 * Feb 2026 
 */
#include "objRecog.h"
#include <iostream>
#include <fstream>
#include <sstream>
#include <filesystem>
#include <algorithm>
using namespace cv;
using namespace std;
namespace fs = std::filesystem; 
int main(int argc, char *argv[]) {
    VideoCapture cap;
    cap.open(0);
    if (!cap.isOpened()) { cerr << "cant open camera" << endl; return -1; }
    cap.set(CAP_PROP_FRAME_WIDTH, 640);
    cap.set(CAP_PROP_FRAME_HEIGHT, 480);
    // load training db
    vector<TrainingEntry> db;
    string dbFile = "object_db.csv";
    loadDB(dbFile, db);
    // load embeddings
    vector<pair<string, vector<float>>> embDB;
    string embFile = "embedding_db.csv";
    {
        ifstream ef(embFile);
        if (ef.is_open()) {
            string line;
            while (getline(ef, line)) {
                if (line.empty()) continue;
                stringstream ss(line);
                string lbl; getline(ss, lbl, ',');
                vector<float> emb;
                string v;
                while (getline(ss, v, ',')) emb.push_back(stof(v));
                embDB.push_back({lbl, emb});
            }
            cout << "Loaded " << embDB.size() << " embeddings" << endl;
        }
    }
    // loading resnet
    cv::dnn::Net resnet;
    bool dnnOK = false;
    vector<string> paths = {"resnet18.onnx", "data/resnet18.onnx", "../data/resnet18.onnx",
                             "resnet18-v2-7.onnx", "data/resnet18-v2-7.onnx", "../data/resnet18-v2-7.onnx"};
    for (auto &p : paths) {
        if (fs::exists(p)) {
            try { resnet = cv::dnn::readNetFromONNX(p); dnnOK = true;
                  cout << "Loaded ResNet18 from " << p << endl;
            } catch(...) { cerr << "Failed loading " << p << endl; }
            break;
        }
    }
    if (!dnnOK) cout << "ResNet not found, DNN wont work" << endl;
    // state vars
    bool showT = false, showM = false, showR = false;
    bool showF = true, classOn = true;
    bool useDNN = false, useMShp = false, evalOn = false;
    int classType = 0;
    int ssNum = 0;
    string lastPred = "";
    vector<ContourEntry> contourDB;
    map<string, map<string, int>> confMat;
    vector<string> labels;
    cout << "\n=== 2D Object Recognition ===" << endl;
    cout << "t-thresh m-morph r-regions f-features" << endl;
    cout << "n-train c-classify d-dnn g-matchshapes" << endl;
    cout << "x-cycle classifier e-eval v-verify p-plot" << endl;
    cout << "s-screenshot q-quit" << endl;
    cout << "==============================\n" << endl;
    Mat frame;
    while (true) {
        cap >> frame;
        if (frame.empty()) continue;
        if (frame.cols > 800) { double s = 800.0/frame.cols; resize(frame, frame, Size(), s, s); }
        Mat thresh, cleaned;
        thresholdImage(frame, thresh);
        morphClean(thresh, cleaned);
        Mat regionMap, stats, centroids;
        int nLabels = segmentRegions(cleaned, regionMap, stats, centroids, 500);
        // find valid regions
        vector<int> valid;
        int minA = (frame.rows * frame.cols) / 200;
        for (int i = 1; i < nLabels; i++) {
            int a = stats.at<int>(i, CC_STAT_AREA);
            int x = stats.at<int>(i, CC_STAT_LEFT), y = stats.at<int>(i, CC_STAT_TOP);
            int w = stats.at<int>(i, CC_STAT_WIDTH), h = stats.at<int>(i, CC_STAT_HEIGHT);
            if (a < minA) continue;
            if (x <= 1 || y <= 1 || x+w >= frame.cols-2 || y+h >= frame.rows-2) continue;
            valid.push_back(i);
        }
        sort(valid.begin(), valid.end(), [&](int a, int b) {
            return stats.at<int>(a, CC_STAT_AREA) > stats.at<int>(b, CC_STAT_AREA);
        });
        if (valid.size() > 5) valid.resize(5);
        Mat output = frame.clone();
        Mat tDisp, mDisp, rDisp;
        cvtColor(thresh, tDisp, COLOR_GRAY2BGR);
        cvtColor(cleaned, mDisp, COLOR_GRAY2BGR);
        colorRegions(regionMap, rDisp, nLabels, valid);
        vector<double> sdevs = computeStdDevs(db);
        // process each region
        for (int rid : valid) {
            ObjectFeatures feat;
            computeFeatures(regionMap, rid, stats, centroids, feat);
            vector<double> fv = featureVector(feat);
            string lbl = ""; double dist = 0;
            if (classOn && !db.empty()) {
                if (useDNN && dnnOK && !embDB.empty()) {
                    Mat pp; preprocessForEmbedding(frame, regionMap, rid, feat, pp, 128);
                    vector<float> emb; computeEmbedding(pp, resnet, emb);
                    lbl = classifyEmbedding(emb, embDB, dist);
                    lbl += " (DNN)";
                } else if (useMShp && !contourDB.empty()) {
                    lbl = classifyMatchShapes(regionMap, rid, contourDB, dist);
                    lbl += " (mShp)";
                } else {
                    if (classType == 0) lbl = classifyNN(fv, db, sdevs, dist);
                    else if (classType == 1) { lbl = classifyKNN(fv, db, sdevs, 3); lbl += " (KNN)"; }
                    else { lbl = classifyCosine(fv, db, sdevs, dist); lbl += " (cos)"; }
                    if (dist > 1.5) lbl = "unknown (" + lbl + "?)";
                }
            }
            if (showF) {
                drawFeatures(output, feat, lbl);
                string fs = "fill:" + to_string(feat.percentFilled).substr(0,4) +
                            " ar:" + to_string(feat.bboxAspectRatio).substr(0,4);
                putText(output, fs, Point(feat.centroid.x-60, feat.centroid.y+50),
                        FONT_HERSHEY_SIMPLEX, 0.5, Scalar(255,255,255), 1);
            }
            if (evalOn && !lbl.empty()) lastPred = lbl;
        }
        imshow("Object Recognition", output);
        if (showT) imshow("Threshold", tDisp);
        if (showM) imshow("Morphological", mDisp);
        if (showR) imshow("Regions", rDisp);
        int key = waitKey(30);
        if (key == -1) continue;
        switch (key & 0xFF) {
        case 'q': goto done;
        case 't': showT = !showT; if(!showT) destroyWindow("Threshold"); break;
        case 'm': showM = !showM; if(!showM) destroyWindow("Morphological"); break;
        case 'r': showR = !showR; if(!showR) destroyWindow("Regions"); break;
        case 'f': showF = !showF; break;
        case 'c': classOn = !classOn; cout << "Classify: " << (classOn?"ON":"OFF") << endl; break;
        case 'd':
            if (dnnOK) { useDNN = !useDNN; cout << "DNN: " << (useDNN?"ON":"OFF") << endl; }
            else cout << "DNN not available" << endl;
            break;
        case 'n': {
            if (valid.empty()) { cout << "Nothing detected" << endl; break; }
            int rid = valid[0];
            ObjectFeatures feat; computeFeatures(regionMap, rid, stats, centroids, feat);
            vector<double> fv = featureVector(feat);
            cout << "Enter label: "; string lbl; getline(cin, lbl);
            if (lbl.empty()) break;
            addToDB(db, lbl, fv); saveDB(dbFile, db);
            sdevs = computeStdDevs(db);
            cout << "Saved '" << lbl << "'" << endl;
            if (dnnOK) {
                Mat pp; preprocessForEmbedding(frame, regionMap, rid, feat, pp, 128);
                vector<float> emb; computeEmbedding(pp, resnet, emb);
                embDB.push_back({lbl, emb});
                ofstream ef(embFile);
                for (auto &e : embDB) { ef << e.first; for (float v : e.second) ef << "," << v; ef << endl; }
                cout << "DNN embedding saved too." << endl;
            }
            Mat cm = (regionMap == rid);
            vector<vector<Point>> cntrs;
            findContours(cm.clone(), cntrs, RETR_EXTERNAL, CHAIN_APPROX_SIMPLE);
            if (!cntrs.empty()) {
                int big = 0;
                for (int c = 1; c < (int)cntrs.size(); c++)
                    if (contourArea(cntrs[c]) > contourArea(cntrs[big])) big = c;
                ContourEntry ce; ce.label = lbl; ce.contour = cntrs[big];
                contourDB.push_back(ce);
                cout << "Contour saved for matchShapes." << endl;
            }
            break;
        }
        case 'g':
            useMShp = !useMShp;
            if (useMShp && contourDB.empty()) { cout << "No contours, train first" << endl; useMShp = false; }
            else cout << "matchShapes: " << (useMShp?"ON":"OFF") << endl;
            break;
        case 'x': {
            classType = (classType+1) % 3;
            string nm[] = {"Nearest Neighbor", "KNN (K=3)", "Cosine Similarity"};
            cout << "Classifier: " << nm[classType] << endl; break;
        }
        case 'e':
            evalOn = !evalOn;
            if (!evalOn && !confMat.empty()) {
                cout << "\n=== Confusion Matrix ===" << endl;
                printConfusionMatrix(confMat, labels);
                cout << "========================\n" << endl;
            }
            cout << "Eval: " << (evalOn?"ON":"OFF") << endl; break;
        case 'v': {
            if (!evalOn) { cout << "Turn on eval first" << endl; break; }
            if (lastPred.empty()) { cout << "No prediction yet" << endl; break; }
            string cl = lastPred;
            size_t pp = cl.rfind(" ("); if (pp != string::npos) cl = cl.substr(0, pp);
            if (cl.find("unknown (") == 0) {
                cl = cl.substr(9); size_t qp = cl.rfind("?)");
                if (qp != string::npos) cl = cl.substr(0, qp);
            }
            cout << "Predicted: " << cl << " | True label (or skip): ";
            string tl; getline(cin, tl);
            if (tl != "skip" && !tl.empty()) {
                confMat[tl][cl]++;
                if (find(labels.begin(), labels.end(), tl) == labels.end()) labels.push_back(tl);
                if (find(labels.begin(), labels.end(), cl) == labels.end()) labels.push_back(cl);
                cout << "Recorded." << endl;
            }
            break;
        }
        case 'p':
            if (embDB.size() >= 2) plotEmbeddings2D(embDB);
            else cout << "Need more embeddings" << endl;
            break;
        case 's': {
            string fn = "screenshot_" + to_string(ssNum++) + ".png";
            imwrite(fn, output); cout << "Saved " << fn << endl; break;
        }
        }
    }
done:
    if (!confMat.empty()) { cout << "\n=== Final Confusion Matrix ===\n"; printConfusionMatrix(confMat, labels); }
    cap.release();
    destroyAllWindows();
    return 0;
} 