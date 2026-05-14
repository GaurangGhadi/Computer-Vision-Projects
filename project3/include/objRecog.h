/*
* objRecog.h 
* CS 5330 Project 3 
* Gaurang Ghadi 
* Feb 2026
*/
#ifndef OBJRECOG_H
#define OBJRECOG_H
#include <opencv2/opencv.hpp>
#include <string>
#include <vector>
#include <map>
// thresholding (from scratch) 
int thresholdImage(cv::Mat &src, cv::Mat &dst);
// morphological stuff (from scratch) 
int morphClean(cv::Mat &src, cv::Mat &dst, int erosionSize = 1, int dilationSize = 2);
int dilate_custom(cv::Mat &src, cv::Mat &dst, int ksize);
int erode_custom(cv::Mat &src, cv::Mat &dst, int ksize);
// connected components 
int segmentRegions(cv::Mat &binary, cv::Mat &regionMap, cv::Mat &stats,
                   cv::Mat &centroids, int minArea = 500);
int colorRegions(cv::Mat &regionMap, cv::Mat &display, int numLabels,
                 std::vector<int> &validRegions);
// features 
struct ObjectFeatures {
    double huMoments[7];
    double percentFilled;
    double bboxAspectRatio;
    double compactness; 
    double orientAngle;
    cv::RotatedRect orientedBBox;
    cv::Point2f centroid;
    cv::Point2f axisStart, axisEnd;
};
int computeFeatures(cv::Mat &regionMap, int regionID, cv::Mat &stats,
                    cv::Mat &centroids, ObjectFeatures &features);
int drawFeatures(cv::Mat &frame, ObjectFeatures &features, const std::string &label = "");
std::vector<double> featureVector(ObjectFeatures &f);
// training db 
struct TrainingEntry {
    std::string label;
    std::vector<double> features;
};
int loadDB(const std::string &filename, std::vector<TrainingEntry> &db);
int saveDB(const std::string &filename, std::vector<TrainingEntry> &db);
int addToDB(std::vector<TrainingEntry> &db, const std::string &label, std::vector<double> &features);
// classification 
std::vector<double> computeStdDevs(std::vector<TrainingEntry> &db);
double scaledEuclidean(std::vector<double> &a, std::vector<double> &b, std::vector<double> &stddevs);
std::string classifyNN(std::vector<double> &features, std::vector<TrainingEntry> &db,
                       std::vector<double> &stddevs, double &bestDist);
std::string classifyKNN(std::vector<double> &features, std::vector<TrainingEntry> &db,
                        std::vector<double> &stddevs, int K = 3);
double cosineDistance(std::vector<double> &a, std::vector<double> &b, std::vector<double> &stddevs);
std::string classifyCosine(std::vector<double> &features, std::vector<TrainingEntry> &db,
                           std::vector<double> &stddevs, double &bestDist);
// confusion matrix 
void printConfusionMatrix(std::map<std::string, std::map<std::string, int>> &matrix,
                          std::vector<std::string> &labels); 
// matchShapes extension 
struct ContourEntry {
    std::string label;
    std::vector<cv::Point> contour;
};
std::string classifyMatchShapes(cv::Mat &regionMap, int regionID,
                                std::vector<ContourEntry> &contourDB, double &bestDist); 
// DNN embedding 
int preprocessForEmbedding(cv::Mat &src, cv::Mat &regionMap, int regionID,
                           ObjectFeatures &features, cv::Mat &output, int targetSize = 128);
int computeEmbedding(cv::Mat &preprocessed, cv::dnn::Net &net, std::vector<float> &embedding);
double ssdDistance(std::vector<float> &a, std::vector<float> &b);
std::string classifyEmbedding(std::vector<float> &embedding,
                              std::vector<std::pair<std::string, std::vector<float>>> &embeddingDB,
                              double &bestDist);
void plotEmbeddings2D(std::vector<std::pair<std::string, std::vector<float>>> &embeddingDB); 
#endif 
