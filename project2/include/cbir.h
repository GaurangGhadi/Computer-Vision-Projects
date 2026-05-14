/*
 * cbir.h
 * Gaurang Ghadi
 * Feb 2026 
 * CS 5330 Project 2
 */
#include <opencv2/opencv.hpp>
#include <opencv2/dnn.hpp>
#ifndef CBIR_H
#define CBIR_H
#include <vector>
#include <string>
struct MatchResult {
    std::string filename;
    double distance;
};
bool compareMatches(const MatchResult &a, const MatchResult &b);
// feature extraction
std::vector<float> extractBaselineFeature(const cv::Mat &img);
std::vector<float> extractColorHistogram(const cv::Mat &img, int bins = 16);
std::vector<float> extractMultiHistogram(const cv::Mat &img, int bins = 8);
std::vector<float> extractTextureHistogram(const cv::Mat &img, int bins = 16);
std::vector<float> extractGaborFeatures(const cv::Mat &img);
std::vector<float> extractGLCMFeatures(const cv::Mat &img);
std::vector<float> extractFourierFeatures(const cv::Mat &img);
std::vector<float> extractLawsFeatures(const cv::Mat &img);
std::vector<float> extractColorTextureFeature(const cv::Mat &img);
std::vector<float> extractCustomFeature(const cv::Mat &img);
std::vector<float> extractBananaFeature(const cv::Mat &img);
std::vector<float> extractBlueTrashCanFeature(const cv::Mat &img);
std::vector<float> extractFaceFeature(const cv::Mat &img, cv::CascadeClassifier &faceCascade);
std::vector<float> extractEdgeDensityFeature(const cv::Mat &img);
std::vector<float> extractDominantColorFeature(const cv::Mat &img);
std::vector<float> extractCompositionFeature(const cv::Mat &img);
std::vector<float> extractDNNEmbedding(const cv::Mat &img, cv::dnn::Net &net);
// distance metrics
double computeSSD(const std::vector<float> &f1, const std::vector<float> &f2);
double computeHistogramIntersection(const std::vector<float> &h1, const std::vector<float> &h2);
double computeMultiHistogramDistance(const std::vector<float> &f1, const std::vector<float> &f2);
double computeTextureColorDistance(const std::vector<float> &f1, const std::vector<float> &f2);
double computeCosineDistance(const std::vector<float> &v1, const std::vector<float> &v2);
double computeChiSquareDistance(const std::vector<float> &h1, const std::vector<float> &h2);

int getImageFiles(const std::string &dirname, std::vector<std::string> &files);
std::vector<MatchResult> findTopMatches(
    const std::vector<float> &targetFeature,
    const std::vector<char *> &filenames,
    const std::vector<std::vector<float>> &features,
    int N,
    double (*distFunc)(const std::vector<float>&, const std::vector<float>&));
std::vector<MatchResult> findTopMatchesStr(
    const std::vector<float> &targetFeature,
    const std::vector<std::string> &filenames,
    const std::vector<std::vector<float>> &features,
    int N,
    double (*distFunc)(const std::vector<float>&, const std::vector<float>&));
std::string getFilename(const std::string &path);
#endif 
