/*
 * main.cpp
 * Gaurang Ghadi
 * Feb 2026 
 * CS 5330 - Project 2 
 * main program for cbir 
 */
#include <iostream>
#include <cstring>
#include "cbir.h"
#include "csv_util.h"
void printUsage(const char *prog) {
    printf("Usage: %s <target> <dir> <method> <num> [csv_file]\n", prog);
    printf("\nMethods:\n");
    printf("  baseline       - 7x7 center patch\n");
    printf("  histogram      - HS color histogram\n");
    printf("  multihistogram - 3-region histograms\n");
    printf("  texture        - color + texture combined\n");
    printf("  dnn            - ResNet18 from csv\n");
    printf("  dnn_live       - ResNet18 computed live\n");
    printf("  custom         - banana finder\n");
    printf("  trashcan       - blue trashcan finder\n");
    printf("  banana         - banana with spatial var\n");
    printf("  face           - face based matching\n");
    printf("  edge           - edge density\n");
    printf("  dominant       - dominant colors\n");
    printf("  composition    - layout features\n");
}
int main(int argc, char *argv[]) {
    if (argc < 5) {
        printUsage(argv[0]);
        return -1;
    }
    char *targetPath = argv[1];
    char *imgDir = argv[2];
    char *method = argv[3];
    int numResults = atoi(argv[4]);
    char *dnnCSV = (argc > 5) ? argv[5] : nullptr;
    // load target
    cv::Mat targetImg = cv::imread(targetPath);
    if (targetImg.empty()) {
        printf("cant load target %s\n", targetPath);
        return -1;
    }
    // get images
    std::vector<std::string> imageFiles;
    if (getImageFiles(imgDir, imageFiles) != 0) {
        printf("cant open dir %s\n", imgDir);
        return -1;
    }
    printf("Found %lu images in database\n", imageFiles.size());
    printf("Target: %s\n", targetPath);
    printf("Method: %s\n\n", method);
    std::vector<float> targetFeature;
    double (*distFunc)(const std::vector<float>&, const std::vector<float>&) = nullptr;
    // dnn from csv 
    if (strcmp(method, "dnn") == 0) {
        if (!dnnCSV) {
            printf("need csv file for dnn method\n");
            return -1;
        }
        std::vector<char *> csvFilenames;
        std::vector<std::vector<float>> csvFeatures;
        if (read_image_data_csv(dnnCSV, csvFilenames, csvFeatures, 0) != 0) {
            printf("cant read csv %s\n", dnnCSV);
            return -1;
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
            printf("target %s not in csv\n", targetName.c_str());
            return -1;
        }
        distFunc = computeCosineDistance;
        std::vector<MatchResult> matches = findTopMatches(
            targetFeature, csvFilenames, csvFeatures, numResults + 1, distFunc);
        printf("Top %d matches:\n", numResults);
        printf("----------------------------------------\n");
        int printed = 0;
        for (auto &m : matches) {
            std::string name = getFilename(m.filename);
            if (name == targetName) continue;
            printf("%d. %s (distance: %.6f)\n", printed + 1, name.c_str(), m.distance);
            if (++printed >= numResults) break;
        }
        for (char *fn : csvFilenames) delete[] fn;
        return 0;
    }
    // for other methods 
    cv::CascadeClassifier faceCascade;
    if (strcmp(method, "baseline") == 0) {
        targetFeature = extractBaselineFeature(targetImg);
        distFunc = computeSSD;
    } else if (strcmp(method, "histogram") == 0) {
        targetFeature = extractColorHistogram(targetImg, 16);
        distFunc = computeHistogramIntersection;
    } else if (strcmp(method, "multihistogram") == 0) {
        targetFeature = extractMultiHistogram(targetImg, 8);
        distFunc = computeMultiHistogramDistance;
    } else if (strcmp(method, "texture") == 0) {
        targetFeature = extractColorTextureFeature(targetImg);
        distFunc = computeTextureColorDistance;
    } else if (strcmp(method, "custom") == 0) {
        targetFeature = extractCustomFeature(targetImg);
        distFunc = computeSSD;
    } else if (strcmp(method, "trashcan") == 0) {
        targetFeature = extractBlueTrashCanFeature(targetImg);
        distFunc = computeSSD;
    } else if (strcmp(method, "banana") == 0) {
        targetFeature = extractBananaFeature(targetImg);
        distFunc = computeSSD;
    } else if (strcmp(method, "face") == 0) {
        if (!faceCascade.load("data/haarcascade_frontalface_default.xml")) {
            printf("cant load face cascade\n");
            return -1;
        }
        targetFeature = extractFaceFeature(targetImg, faceCascade);
        distFunc = computeSSD;
    } else if (strcmp(method, "edge") == 0) {
        targetFeature = extractEdgeDensityFeature(targetImg);
        distFunc = computeChiSquareDistance;
    } else if (strcmp(method, "dominant") == 0) {
        targetFeature = extractDominantColorFeature(targetImg);
        distFunc = computeSSD;
    } else if (strcmp(method, "composition") == 0) {
        targetFeature = extractCompositionFeature(targetImg);
        distFunc = computeSSD;
    } else if (strcmp(method, "dnn_live") == 0) {
        // live dnn 
        cv::dnn::Net dnnNet = cv::dnn::readNet("data/resnet18-v2-7.onnx");
        if (dnnNet.empty()) {
            printf("cant load onnx model\n");
            return -1;
        }
        printf("Loaded ResNet18 model successfully\n");
        targetFeature = extractDNNEmbedding(targetImg, dnnNet);
        if (targetFeature.empty()) {
            printf("failed to get target embedding\n");
            return -1;
        }
        printf("Target embedding: %lu dimensions\n", targetFeature.size());
        distFunc = computeCosineDistance;
        printf("Computing embeddings for %lu images...\n", imageFiles.size());
        std::vector<std::string> filenames;
        std::vector<std::vector<float>> features;
        for (size_t i = 0; i < imageFiles.size(); i++) {
            cv::Mat img = cv::imread(imageFiles[i]);
            if (img.empty()) continue;
            std::vector<float> emb = extractDNNEmbedding(img, dnnNet);
            if (!emb.empty()) {
                filenames.push_back(imageFiles[i]);
                features.push_back(emb);
            }
            if ((i + 1) % 100 == 0)
                printf("  %lu / %lu done\n", i + 1, imageFiles.size());
        }
        printf("Computed %lu embeddings\n", features.size());
        std::vector<MatchResult> matches = findTopMatchesStr(
            targetFeature, filenames, features, numResults + 1, distFunc);
        std::string targetName = getFilename(targetPath);
        printf("\nTop %d matches:\n", numResults);
        printf("----------------------------------------\n");
        int printed = 0;
        for (auto &m : matches) {
            std::string name = getFilename(m.filename);
            if (name == targetName) continue;
            printf("%d. %s (distance: %.6f)\n", printed + 1, name.c_str(), m.distance);
            if (++printed >= numResults) break;
        }
        return 0;
    } else {
        printf("unknown method: %s\n", method);
        printUsage(argv[0]);
        return -1;
    }
    // compute features for all images
    printf("Computing features for database images...\n");
    std::vector<std::string> filenames;
    std::vector<std::vector<float>> features;
    for (auto &imgPath : imageFiles) {
        cv::Mat img = cv::imread(imgPath);
        if (img.empty()) continue;
        std::vector<float> feat;
        if (strcmp(method, "baseline") == 0) feat = extractBaselineFeature(img);
        else if (strcmp(method, "histogram") == 0) feat = extractColorHistogram(img, 16);
        else if (strcmp(method, "multihistogram") == 0) feat = extractMultiHistogram(img, 8);
        else if (strcmp(method, "texture") == 0) feat = extractColorTextureFeature(img);
        else if (strcmp(method, "custom") == 0) feat = extractCustomFeature(img);
        else if (strcmp(method, "trashcan") == 0) feat = extractBlueTrashCanFeature(img);
        else if (strcmp(method, "banana") == 0) feat = extractBananaFeature(img);
        else if (strcmp(method, "face") == 0) feat = extractFaceFeature(img, faceCascade);
        else if (strcmp(method, "edge") == 0) feat = extractEdgeDensityFeature(img);
        else if (strcmp(method, "dominant") == 0) feat = extractDominantColorFeature(img);
        else if (strcmp(method, "composition") == 0) feat = extractCompositionFeature(img);
        filenames.push_back(imgPath);
        features.push_back(feat);
    }
    // get matches
    int matchCount = (strcmp(method, "custom") == 0) ? (int)filenames.size() : numResults + 1;
    std::vector<MatchResult> matches = findTopMatchesStr(
        targetFeature, filenames, features, matchCount, distFunc);
    // print results
    std::string targetName = getFilename(targetPath);
    printf("\nTop %d matches:\n", numResults);
    printf("----------------------------------------\n");
    int printed = 0;
    for (auto &m : matches) {
        std::string name = getFilename(m.filename);
        if (name == targetName) continue;
        printf("%d. %s (distance: %.6f)\n", printed + 1, name.c_str(), m.distance);
        if (++printed >= numResults) break;
    }
    // show least similar for custom
    if (strcmp(method, "custom") == 0 && matches.size() > 1) {
        printf("\nLeast similar:\n");
        printf("----------------------------------------\n");
        for (int i = matches.size() - 1; i >= 0; i--) {
            std::string name = getFilename(matches[i].filename);
            if (name != targetName) {
                printf("%s (distance: %.6f)\n", name.c_str(), matches[i].distance);
                break;
            }
        }
    }
    return 0;
}
