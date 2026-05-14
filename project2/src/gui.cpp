/*
 * gui.cpp
 * Gaurang Ghadi
 * CS 5330 Project 2
 * Feb 2026
 * simple gui for browsing cbir results
 * press n/p to cycle methods, q to quit
 */
#include <opencv2/opencv.hpp>
#include <opencv2/dnn.hpp>
#include <iostream>
#include "cbir.h"
#include "csv_util.h"
// check if theres enough blue pixels for trashcan
bool hasBlueContent(const cv::Mat &img) {
    cv::Mat hsv;
    cv::cvtColor(img, hsv, cv::COLOR_BGR2HSV); 
    int blueCnt = 0;
    int total = img.rows * img.cols; 
    for (int y = 0; y < hsv.rows; y++) {
        for (int x = 0; x < hsv.cols; x++) {
            cv::Vec3b p = hsv.at<cv::Vec3b>(y, x);
            if (p[0] >= 100 && p[0] <= 130 && p[1] > 80 && p[2] > 50)
                blueCnt++;
        }
    }
    return (float)blueCnt / total > 0.05f;
} 
// check for yellow (banana)
bool hasYellowContent(const cv::Mat &img) {
    cv::Mat hsv;
    cv::cvtColor(img, hsv, cv::COLOR_BGR2HSV); 
    int yellowCnt = 0;
    int total = img.rows * img.cols; 
    for (int y = 0; y < hsv.rows; y++) {
        for (int x = 0; x < hsv.cols; x++) {
            cv::Vec3b p = hsv.at<cv::Vec3b>(y, x);
            if (p[0] >= 20 && p[0] <= 35 && p[1] > 80 && p[2] > 120)
                yellowCnt++;
        }
    }
    return (float)yellowCnt / total > 0.03f;
} 
// check for faces
bool hasFaces(const cv::Mat &img, cv::CascadeClassifier &cascade) {
    cv::Mat gray;
    cv::cvtColor(img, gray, cv::COLOR_BGR2GRAY);
    std::vector<cv::Rect> faces;
    cascade.detectMultiScale(gray, faces, 1.1, 3, 0, cv::Size(30, 30));
    return !faces.empty();
} 
std::string g_imgDir;
std::string g_targetPath;
std::vector<std::string> g_methods = {"baseline", "histogram", "multihistogram", "texture", "dnn", "dnn_live", "custom", "edge", "dominant", "composition"};
int g_methodIdx = 1;
int g_numResults = 8; 
std::vector<MatchResult> computeMatches(const cv::Mat &targetImg, const std::string &method,
                                         const std::vector<std::string> &imageFiles,
                                         cv::CascadeClassifier &faceCascade,
                                         const std::string &targetPath) {
    std::vector<float> targetFeature;
    double (*distFunc)(const std::vector<float>&, const std::vector<float>&) = nullptr; 
    // dnn from csv
    if (method == "dnn") {
        std::vector<char *> csvFilenames;
        std::vector<std::vector<float>> csvFeatures; 
        const char* csvPaths[] = {"data/ResNet18_olym.csv", "data/resnet18_features.csv",
                                   "ResNet18_olym.csv", "resnet18_features.csv"};
        char csvPath[256] = ""; 
        for (int i = 0; i < 4; i++) {
            FILE *fp = fopen(csvPaths[i], "r");
            if (fp) { fclose(fp); strcpy(csvPath, csvPaths[i]); break; }
        } 
        if (strlen(csvPath) == 0 || read_image_data_csv(csvPath, csvFilenames, csvFeatures, 0) != 0) {
            std::cout << "csv not found for dnn" << std::endl;
            return {};
        } 
        std::string targetName = getFilename(targetPath);
        int targetIdx = -1;
        for (size_t i = 0; i < csvFilenames.size(); i++) {
            if (getFilename(csvFilenames[i]) == targetName) {
                targetIdx = i;
                targetFeature = csvFeatures[i];
                break;
            }
        } 
        if (targetIdx < 0) {
            std::cout << "target not in csv" << std::endl;
            for (char *fn : csvFilenames) delete[] fn;
            return {};
        } 
        distFunc = computeCosineDistance;
        std::vector<MatchResult> matches = findTopMatches(targetFeature, csvFilenames, csvFeatures, g_numResults + 1, distFunc); 
        for (auto &m : matches)
            m.filename = g_imgDir + "/" + getFilename(m.filename); 
        for (char *fn : csvFilenames) delete[] fn;
        return matches;
    } 
    // dnn live
    if (method == "dnn_live") {
        cv::dnn::Net dnnNet = cv::dnn::readNet("data/resnet18-v2-7.onnx");
        if (dnnNet.empty()) {
            std::cout << "cant load onnx model" << std::endl;
            return {};
        } 
        std::cout << "computing live embeddings..." << std::endl;
        targetFeature = extractDNNEmbedding(targetImg, dnnNet);
        distFunc = computeCosineDistance; 
        std::vector<std::string> filenames;
        std::vector<std::vector<float>> features; 
        int cnt = 0;
        for (auto &path : imageFiles) {
            cv::Mat img = cv::imread(path);
            if (img.empty()) continue;
            filenames.push_back(path);
            features.push_back(extractDNNEmbedding(img, dnnNet));
            if (++cnt % 100 == 0) std::cout << "  " << cnt << "/" << imageFiles.size() << std::endl;
        }
        std::cout << "done" << std::endl; 
        return findTopMatchesStr(targetFeature, filenames, features, g_numResults + 1, distFunc);
    } 
    // other methods
    if (method == "baseline") { targetFeature = extractBaselineFeature(targetImg); distFunc = computeSSD; }
    else if (method == "histogram") { targetFeature = extractColorHistogram(targetImg, 16); distFunc = computeHistogramIntersection; }
    else if (method == "multihistogram") { targetFeature = extractMultiHistogram(targetImg, 8); distFunc = computeMultiHistogramDistance; }
    else if (method == "texture") { targetFeature = extractColorTextureFeature(targetImg); distFunc = computeTextureColorDistance; }
    else if (method == "custom") { targetFeature = extractCustomFeature(targetImg); distFunc = computeSSD; }
    else if (method == "trashcan") { targetFeature = extractBlueTrashCanFeature(targetImg); distFunc = computeSSD; }
    else if (method == "banana") { targetFeature = extractBananaFeature(targetImg); distFunc = computeSSD; }
    else if (method == "face") { targetFeature = extractFaceFeature(targetImg, faceCascade); distFunc = computeSSD; }
    else if (method == "edge") { targetFeature = extractEdgeDensityFeature(targetImg); distFunc = computeChiSquareDistance; }
    else if (method == "dominant") { targetFeature = extractDominantColorFeature(targetImg); distFunc = computeSSD; }
    else if (method == "composition") { targetFeature = extractCompositionFeature(targetImg); distFunc = computeSSD; } 
    std::vector<std::string> filenames;
    std::vector<std::vector<float>> features; 
    for (auto &path : imageFiles) {
        cv::Mat img = cv::imread(path);
        if (img.empty()) continue; 
        std::vector<float> feat;
        if (method == "baseline") feat = extractBaselineFeature(img);
        else if (method == "histogram") feat = extractColorHistogram(img, 16);
        else if (method == "multihistogram") feat = extractMultiHistogram(img, 8);
        else if (method == "texture") feat = extractColorTextureFeature(img);
        else if (method == "custom") feat = extractCustomFeature(img);
        else if (method == "trashcan") feat = extractBlueTrashCanFeature(img);
        else if (method == "banana") feat = extractBananaFeature(img);
        else if (method == "face") feat = extractFaceFeature(img, faceCascade);
        else if (method == "edge") feat = extractEdgeDensityFeature(img);
        else if (method == "dominant") feat = extractDominantColorFeature(img);
        else if (method == "composition") feat = extractCompositionFeature(img); 
        filenames.push_back(path);
        features.push_back(feat);
    } 
    return findTopMatchesStr(targetFeature, filenames, features, g_numResults + 1, distFunc);
} 
// make the display window
cv::Mat createDisplay(const std::string &targetPath, const std::vector<MatchResult> &matches, const std::string &method) {
    cv::Mat target = cv::imread(targetPath); 
    int thumbW = 160, thumbH = 120;
    int pad = 8;
    int cols = 4, rows = 2; 
    int dispW = pad + thumbW + pad + (thumbW + pad) * cols + pad;
    int dispH = pad + 30 + thumbH * rows + 50 * rows + pad + 40; 
    cv::Mat display(dispH, dispW, CV_8UC3, cv::Scalar(50, 50, 50)); 
    std::string title = "CBIR - Method: " + method;
    cv::putText(display, title, cv::Point(pad, 25), cv::FONT_HERSHEY_SIMPLEX, 0.7, cv::Scalar(255, 255, 255), 2); 
    // target image
    cv::Mat targetThumb;
    cv::resize(target, targetThumb, cv::Size(thumbW, thumbH));
    targetThumb.copyTo(display(cv::Rect(pad, 40, thumbW, thumbH))); 
    cv::rectangle(display, cv::Point(pad, 40 + thumbH), cv::Point(pad + thumbW, 40 + thumbH + 20), cv::Scalar(0, 100, 0), -1);
    cv::putText(display, "TARGET", cv::Point(pad + 50, 40 + thumbH + 15), cv::FONT_HERSHEY_SIMPLEX, 0.5, cv::Scalar(255, 255, 255), 1);
    cv::putText(display, getFilename(targetPath), cv::Point(pad, 40 + thumbH + 35), cv::FONT_HERSHEY_SIMPLEX, 0.4, cv::Scalar(200, 200, 200), 1); 
    // matches
    std::string targetName = getFilename(targetPath);
    int shown = 0, idx = 0;
    int startX = pad + thumbW + pad * 2; 
    while (shown < g_numResults && idx < (int)matches.size()) {
        std::string matchName = getFilename(matches[idx].filename);
        if (matchName == targetName) { idx++; continue; } 
        cv::Mat matchImg = cv::imread(matches[idx].filename);
        if (matchImg.empty()) { idx++; continue; } 
        cv::Mat matchThumb;
        cv::resize(matchImg, matchThumb, cv::Size(thumbW, thumbH)); 
        int row = shown / cols;
        int col = shown % cols;
        int x = startX + col * (thumbW + pad);
        int y = 40 + row * (thumbH + 50); 
        matchThumb.copyTo(display(cv::Rect(x, y, thumbW, thumbH))); 
        char rankStr[10];
        sprintf(rankStr, "#%d", shown + 1);
        cv::rectangle(display, cv::Point(x, y), cv::Point(x + 30, y + 20), cv::Scalar(0, 0, 150), -1);
        cv::putText(display, rankStr, cv::Point(x + 3, y + 15), cv::FONT_HERSHEY_SIMPLEX, 0.45, cv::Scalar(255, 255, 255), 1); 
        char info[100];
        sprintf(info, "%s (%.4f)", matchName.c_str(), matches[idx].distance);
        cv::putText(display, info, cv::Point(x, y + thumbH + 15), cv::FONT_HERSHEY_SIMPLEX, 0.35, cv::Scalar(200, 200, 200), 1); 
        shown++;
        idx++;
    } 
    // controls
    cv::putText(display, "[N]ext  [P]rev  [Q]uit", cv::Point(pad, dispH - 15), cv::FONT_HERSHEY_SIMPLEX, 0.5, cv::Scalar(150, 150, 150), 1); 
    return display;
} 
int main(int argc, char *argv[]) {
    std::cout << "=== CBIR GUI ===" << std::endl;
    std::cout << "\nMethods:" << std::endl;
    std::cout << "  baseline, histogram, multihistogram, texture, dnn, dnn_live, custom," << std::endl;
    std::cout << "  edge, dominant, composition, trashcan*, banana*, face*" << std::endl;
    std::cout << "  (* auto-enabled based on image content)" << std::endl; 
    std::cout << "\nImage dir (default: data/olympus): ";
    std::getline(std::cin, g_imgDir);
    if (g_imgDir.empty()) g_imgDir = "data/olympus"; 
    std::cout << "Target image: ";
    std::getline(std::cin, g_targetPath); 
    std::cout << "Starting method (default: histogram): ";
    std::string startMethod;
    std::getline(std::cin, startMethod);
    if (!startMethod.empty()) {
        for (int i = 0; i < (int)g_methods.size(); i++) {
            if (g_methods[i] == startMethod) { g_methodIdx = i; break; }
        }
    } 
    cv::Mat targetImg = cv::imread(g_targetPath);
    if (targetImg.empty()) {
        std::cout << "cant load " << g_targetPath << std::endl;
        return -1;
    } 
    std::vector<std::string> imageFiles;
    if (getImageFiles(g_imgDir, imageFiles) != 0) {
        std::cout << "cant open " << g_imgDir << std::endl;
        return -1;
    }
    std::cout << "Found " << imageFiles.size() << " images" << std::endl; 
    cv::CascadeClassifier faceCascade;
    faceCascade.load("data/haarcascade_frontalface_default.xml");  
    g_methods = {"baseline", "histogram", "multihistogram", "texture", "dnn", "dnn_live", "custom", "edge", "dominant", "composition"};
    
    if (hasBlueContent(targetImg)) {
        g_methods.push_back("trashcan");
        std::cout << "Target has blue content - trashcan method enabled" << std::endl;
    }
    if (hasYellowContent(targetImg)) {
        g_methods.push_back("banana");
        std::cout << "Target has yellow content - banana method enabled" << std::endl;
    }
    if (hasFaces(targetImg, faceCascade)) {
        g_methods.push_back("face");
        std::cout << "Target has faces - face method enabled" << std::endl;
    } 
    std::cout << "\nControls: [N]ext [P]rev [Q]uit" << std::endl; 
    cv::namedWindow("CBIR Results", cv::WINDOW_AUTOSIZE); 
    while (true) {
        std::string method = g_methods[g_methodIdx];
        std::cout << "\nComputing " << method << "..." << std::endl; 
        std::vector<MatchResult> matches = computeMatches(targetImg, method, imageFiles, faceCascade, g_targetPath); 
        if (matches.empty()) {
            std::cout << "method failed, trying next..." << std::endl;
            g_methodIdx = (g_methodIdx + 1) % g_methods.size();
            continue;
        } 
        cv::Mat display = createDisplay(g_targetPath, matches, method);
        cv::imshow("CBIR Results", display); 
        int key = cv::waitKey(0);
        if (key == 'q' || key == 'Q' || key == 27) break;
        else if (key == 'n' || key == 'N') g_methodIdx = (g_methodIdx + 1) % g_methods.size();
        else if (key == 'p' || key == 'P') g_methodIdx = (g_methodIdx - 1 + g_methods.size()) % g_methods.size();
    } 
    cv::destroyAllWindows();
    return 0;
}
