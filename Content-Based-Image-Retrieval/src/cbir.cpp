/*
 * cbir.cpp
 * Gaurang Ghadi 
 * Feb 2026
 * CS 5330 Project 2
 */
#include <opencv2/opencv.hpp>
#include <opencv2/dnn.hpp>
#include "cbir.h"
#include <cmath>
#include <algorithm>
#include <dirent.h>
#include <cstring>
// compare function for sorting matches by distance
bool compareMatches(const MatchResult &a, const MatchResult &b) {
    return a.distance < b.distance;
}
std::string getFilename(const std::string &path) {
    size_t pos = path.rfind('/');
    if (pos != std::string::npos) {
        return path.substr(pos + 1);
    }
    pos = path.rfind('\\');
    if (pos != std::string::npos) {
        return path.substr(pos + 1);
    }
    return path;
}
// Task 1: extract 7x7 center patch
std::vector<float> extractBaselineFeature(const cv::Mat &img) {
    std::vector<float> feat;
    int cx = img.cols / 2;
    int cy = img.rows / 2;
    for (int y = cy - 3; y <= cy + 3; y++) {
        for (int x = cx - 3; x <= cx + 3; x++) {
            cv::Vec3b pixel = img.at<cv::Vec3b>(y, x);
            feat.push_back(pixel[0]); 
            feat.push_back(pixel[1]); 
            feat.push_back(pixel[2]); 
        }
    }
    return feat; 
}
// Task 2: Hue-Saturation 2D histogram 
std::vector<float> extractColorHistogram(const cv::Mat &img, int bins) {
    // Convert to HSV color space
    cv::Mat hsv;
    cv::cvtColor(img, hsv, cv::COLOR_BGR2HSV);
    int hBins = bins; 
    int sBins = bins; 
    cv::Mat hist = cv::Mat::zeros(hBins, sBins, CV_32F);
    int totalPixels = 0;
    for (int y = 0; y < hsv.rows; y++) {
        for (int x = 0; x < hsv.cols; x++) {
            cv::Vec3b pix = hsv.at<cv::Vec3b>(y, x);
            int h = pix[0]; 
            int s = pix[1]; 
            int hBin = h * hBins / 180;
            int sBin = s * sBins / 256;
            hBin = std::min(hBin, hBins - 1);
            sBin = std::min(sBin, sBins - 1);
            hist.at<float>(hBin, sBin) += 1.0f;
            totalPixels++;
        }
    }
    // normalize
    if (totalPixels > 0) {
        hist /= totalPixels;
    }
    std::vector<float> result;
    for (int i = 0; i < hBins; i++) {
        for (int j = 0; j < sBins; j++) {
            result.push_back(hist.at<float>(i, j));
        }
    }
    return result;
}
// Task 3: multi-histogram 
std::vector<float> extractMultiHistogram(const cv::Mat &img, int bins) {
    cv::Mat hsv;
    cv::cvtColor(img, hsv, cv::COLOR_BGR2HSV);
    int hBins = bins;
    int sBins = bins;
    // Three regions: top, middle, bottom thirds
    cv::Mat topHist = cv::Mat::zeros(hBins, sBins, CV_32F);
    cv::Mat midHist = cv::Mat::zeros(hBins, sBins, CV_32F);
    cv::Mat botHist = cv::Mat::zeros(hBins, sBins, CV_32F);
    int third1 = img.rows / 3;
    int third2 = 2 * img.rows / 3;
    int topCount = 0, midCount = 0, botCount = 0;
    for (int y = 0; y < hsv.rows; y++) {
        for (int x = 0; x < hsv.cols; x++) {
            cv::Vec3b pix = hsv.at<cv::Vec3b>(y, x);
            int h = pix[0]; 
            int s = pix[1]; 
            int hBin = h * hBins / 180;
            int sBin = s * sBins / 256;
            hBin = std::min(hBin, hBins - 1);
            sBin = std::min(sBin, sBins - 1); 
            if (y < third1) {
                topHist.at<float>(hBin, sBin) += 1.0f;
                topCount++;
            } else if (y < third2) {
                midHist.at<float>(hBin, sBin) += 1.0f;
                midCount++;
            } else {
                botHist.at<float>(hBin, sBin) += 1.0f;
                botCount++;
            }
        }
    }
    // normalize each histogram
    if (topCount > 0) topHist /= topCount;
    if (midCount > 0) midHist /= midCount;
    if (botCount > 0) botHist /= botCount;
    std::vector<float> combined;
    for (int i = 0; i < hBins; i++) {
        for (int j = 0; j < sBins; j++) {
            combined.push_back(topHist.at<float>(i, j));
        }
    }
    for (int i = 0; i < hBins; i++) {
        for (int j = 0; j < sBins; j++) {
            combined.push_back(midHist.at<float>(i, j));
        }
    }
    for (int i = 0; i < hBins; i++) {
        for (int j = 0; j < sBins; j++) {
            combined.push_back(botHist.at<float>(i, j));
        }
    }
    return combined;
} 
// compute Sobel magnitude
cv::Mat computeSobelMagnitude(const cv::Mat &img) {
    cv::Mat gray;
    if (img.channels() == 3) {
        cv::cvtColor(img, gray, cv::COLOR_BGR2GRAY);
    } else {
        gray = img.clone();
    }
    cv::Mat sobelX, sobelY;
    cv::Sobel(gray, sobelX, CV_32F, 1, 0, 3);
    cv::Sobel(gray, sobelY, CV_32F, 0, 1, 3);
    cv::Mat mag;
    cv::magnitude(sobelX, sobelY, mag);
    return mag;
} 
// Task 4: texture 
std::vector<float> extractTextureHistogram(const cv::Mat &img, int bins) {
    cv::Mat gray;
    if (img.channels() == 3) {
        cv::cvtColor(img, gray, cv::COLOR_BGR2GRAY);
    } else {
        gray = img.clone();
    }
    gray.convertTo(gray, CV_32F); 
    cv::Mat sobelX, sobelY;
    cv::Sobel(gray, sobelX, CV_32F, 1, 0, 3);
    cv::Sobel(gray, sobelY, CV_32F, 0, 1, 3);
    cv::Mat mag, orient;
    cv::cartToPolar(sobelX, sobelY, mag, orient, true); 
    // 2D histogram: magnitude x orientation
    int magBins = bins;
    int orientBins = bins;
    cv::Mat hist = cv::Mat::zeros(magBins, orientBins, CV_32F);
    int count = 0; 
    double minVal, maxVal;
    cv::minMaxLoc(mag, &minVal, &maxVal);
    if (maxVal < 1.0) maxVal = 1.0;
    for (int y = 0; y < mag.rows; y++) {
        for (int x = 0; x < mag.cols; x++) {
            float m = mag.at<float>(y, x);
            float o = orient.at<float>(y, x); 
            float mNorm = m / (float)maxVal; 
            int mBin = (int)(mNorm * magBins);
            int oBin = (int)(o * orientBins / 360.0f);  
            mBin = std::max(0, std::min(mBin, magBins - 1));
            oBin = std::max(0, std::min(oBin, orientBins - 1)); 
            hist.at<float>(mBin, oBin) += 1.0f;
            count++;
        }
    } 
    // normalize
    if (count > 0) {
        hist /= count;
    } 
    std::vector<float> result;
    for (int i = 0; i < magBins; i++) {
        for (int j = 0; j < orientBins; j++) {
            result.push_back(hist.at<float>(i, j));
        }
    } 
    return result;
} 
// Extension: Gabor filter 
std::vector<float> extractGaborFeatures(const cv::Mat &img) {
    cv::Mat gray;
    if (img.channels() == 3) {
        cv::cvtColor(img, gray, cv::COLOR_BGR2GRAY);
    } else {
        gray = img.clone();
    }
    gray.convertTo(gray, CV_32F);
    std::vector<float> features; 
    std::vector<double> orientations = {0, 45, 90, 135}; 
    std::vector<double> wavelengths = {4, 8, 16};  
    double sigma = 4.0;
    double gamma = 0.5; 
    double psi = 0;  
    for (double lambda : wavelengths) {
        for (double theta : orientations) {
            double thetaRad = theta * CV_PI / 180.0; 
            int ksize = (int)(sigma * 6) | 1; 
            cv::Mat kernel = cv::getGaborKernel(
                cv::Size(ksize, ksize), sigma, thetaRad, lambda, gamma, psi, CV_32F
            );   
            cv::Mat filtered;
            cv::filter2D(gray, filtered, CV_32F, kernel); 
            // Compute mean and std 
            cv::Scalar mean, stddev;
            cv::meanStdDev(filtered, mean, stddev); 
            features.push_back(mean[0] / 255.0f); 
            features.push_back(stddev[0] / 128.0f); 
        }
    } 
    return features; 
} 
// Extension: Gray Level Co-occurrence Matrix (GLCM) 
std::vector<float> extractGLCMFeatures(const cv::Mat &img) {
    cv::Mat gray;
    if (img.channels() == 3) {
        cv::cvtColor(img, gray, cv::COLOR_BGR2GRAY);
    } else {
        gray = img.clone();
    } 
    int levels = 16;
    cv::Mat quantized;
    gray.convertTo(quantized, CV_8U, (levels - 1) / 255.0); 
    std::vector<float> allFeatures; 
    std::vector<std::pair<int,int>> offsets = {{1,0}, {1,1}, {0,1}, {-1,1}}; 
    for (auto &offset : offsets) {
        int dx = offset.first;
        int dy = offset.second; 
        cv::Mat glcm = cv::Mat::zeros(levels, levels, CV_32F);
        int count = 0; 
        for (int y = std::max(0, -dy); y < quantized.rows - std::max(0, dy); y++) {
            for (int x = std::max(0, -dx); x < quantized.cols - std::max(0, dx); x++) {
                int i = quantized.at<uchar>(y, x);
                int j = quantized.at<uchar>(y + dy, x + dx); 
                i = std::min(i, levels - 1);
                j = std::min(j, levels - 1);
                glcm.at<float>(i, j) += 1.0f;
                count++;
            }
        } 
        // Normalize 
        if (count > 0) {
            glcm /= count;
        }
        // Compute features
        float energy = 0.0f; 
        float entropy = 0.0f; 
        float contrast = 0.0f; 
        float homogeneity = 0.0f; 

        for (int i = 0; i < levels; i++) {
            for (int j = 0; j < levels; j++) {
                float p = glcm.at<float>(i, j);
                if (p > 0) {
                    energy += p * p;
                    entropy -= p * std::log2(p + 1e-10);
                    contrast += (i - j) * (i - j) * p;
                    homogeneity += p / (1.0f + std::abs(i - j));
                }
            }
        } 
        allFeatures.push_back(energy); 
        allFeatures.push_back(entropy / 8.0f); 
        allFeatures.push_back(contrast / (levels * levels)); 
        allFeatures.push_back(homogeneity); 
    } 
    return allFeatures; 
} 
// Extension: Fourier Transform 
std::vector<float> extractFourierFeatures(const cv::Mat &img) {
    cv::Mat gray;
    if (img.channels() == 3) {
        cv::cvtColor(img, gray, cv::COLOR_BGR2GRAY);
    } else {
        gray = img.clone();
    }
    gray.convertTo(gray, CV_32F); 
    int m = cv::getOptimalDFTSize(gray.rows);
    int n = cv::getOptimalDFTSize(gray.cols);
    cv::Mat padded;
    cv::copyMakeBorder(gray, padded, 0, m - gray.rows, 0, n - gray.cols,
                       cv::BORDER_CONSTANT, cv::Scalar::all(0)); 
    // DFT
    cv::Mat complexImg;
    cv::dft(padded, complexImg, cv::DFT_COMPLEX_OUTPUT);  
    std::vector<cv::Mat> planes(2);
    cv::split(complexImg, planes); 
    cv::Mat magImg;
    cv::magnitude(planes[0], planes[1], magImg); 
    magImg += cv::Scalar::all(1);
    cv::log(magImg, magImg); 
    cv::normalize(magImg, magImg, 0, 1, cv::NORM_MINMAX); 
    cv::Mat resized;
    cv::resize(magImg, resized, cv::Size(16, 16), 0, 0, cv::INTER_AREA); 
    // Convert to vector 
    std::vector<float> features;
    features.reserve(256);
    for (int i = 0; i < 16; i++) {
        for (int j = 0; j < 16; j++) {
            features.push_back(resized.at<float>(i, j));
        }
    } 
    return features; 
}
// Extension: Laws texture energy 
std::vector<float> extractLawsFeatures(const cv::Mat &img) {
    cv::Mat gray;
    if (img.channels() == 3) {
        cv::cvtColor(img, gray, cv::COLOR_BGR2GRAY);
    } else {
        gray = img.clone();
    }
    gray.convertTo(gray, CV_32F); 
    std::vector<std::vector<float>> kernels1D = {
        {1, 4, 6, 4, 1}, 
        {-1, -2, 0, 2, 1}, 
        {-1, 0, 2, 0, -1}, 
        {1, -4, 6, -4, 1}, 
        {-1, 2, 0, -2, 1} 
    }; 
    std::vector<float> features;  
    std::vector<std::pair<int,int>> filterPairs = {
        {0,1}, {1,0}, 
        {0,2}, {2,0}, 
        {1,1}, 
        {1,2}, {2,1}, 
        {2,2}, 
        {0,3} 
    }; 
    for (auto &pair : filterPairs) { 
        cv::Mat kernel = cv::Mat::zeros(5, 5, CV_32F);
        for (int i = 0; i < 5; i++) {
            for (int j = 0; j < 5; j++) {
                kernel.at<float>(i, j) = kernels1D[pair.first][i] * kernels1D[pair.second][j];
            }
        } 
        double sum = cv::sum(cv::abs(kernel))[0];
        if (sum > 0) kernel /= sum;  
        cv::Mat filtered;
        cv::filter2D(gray, filtered, CV_32F, kernel); 
        // Compute texture energy (mean of absolute values)
        cv::Mat absFiltered = cv::abs(filtered);
        cv::Scalar mean, stddev;
        cv::meanStdDev(absFiltered, mean, stddev); 
        features.push_back(mean[0] / 50.0f); 
        features.push_back(stddev[0] / 50.0f); 
    } 
    return features; 
} 
// Task 4: color and texture 
std::vector<float> extractColorTextureFeature(const cv::Mat &img) { 
    int bins = 8;
    std::vector<float> colorHist(bins * bins * bins, 0.0f);
    int colorCount = 0; 
    for (int y = 0; y < img.rows; y++) {
        for (int x = 0; x < img.cols; x++) {
            cv::Vec3b pix = img.at<cv::Vec3b>(y, x); 
            int bBin = pix[0] * bins / 256;
            int gBin = pix[1] * bins / 256;
            int rBin = pix[2] * bins / 256; 
            bBin = std::min(bBin, bins - 1);
            gBin = std::min(gBin, bins - 1);
            rBin = std::min(rBin, bins - 1); 
            colorHist[rBin * bins * bins + gBin * bins + bBin] += 1.0f;
            colorCount++;
        }
    } 
    for (size_t i = 0; i < colorHist.size(); i++) {
        if (colorCount > 0) colorHist[i] /= colorCount;
    }  
    std::vector<float> texHist = extractTextureHistogram(img, 16); 
    std::vector<float> gaborFeat = extractGaborFeatures(img); 
    std::vector<float> glcmFeat = extractGLCMFeatures(img); 
    std::vector<float> fourierFeat = extractFourierFeatures(img); 
    std::vector<float> lawsFeat = extractLawsFeatures(img); 
    std::vector<float> combined;
    combined.insert(combined.end(), colorHist.begin(), colorHist.end());
    combined.insert(combined.end(), texHist.begin(), texHist.end());
    combined.insert(combined.end(), gaborFeat.begin(), gaborFeat.end());
    combined.insert(combined.end(), glcmFeat.begin(), glcmFeat.end());
    combined.insert(combined.end(), fourierFeat.begin(), fourierFeat.end());
    combined.insert(combined.end(), lawsFeat.begin(), lawsFeat.end()); 
    return combined;
} 
// Task 7: custom feature 
std::vector<float> extractCustomFeature(const cv::Mat &img) {
    cv::Mat hsv;
    cv::cvtColor(img, hsv, cv::COLOR_BGR2HSV); 
    std::vector<float> feat;
    int totalPixels = img.rows * img.cols; 
    // Banana yellow is very specific: bright, saturated yellow
    int bananaYellowCount = 0;
    int greenCount = 0; 
    int brownCount = 0; 
    int whiteCount = 0;
    int darkCount = 0; 
    float yellowCenterX = 0, yellowCenterY = 0; 
    for (int y = 0; y < hsv.rows; y++) {
        for (int x = 0; x < hsv.cols; x++) {
            cv::Vec3b pix = hsv.at<cv::Vec3b>(y, x);
            int h = pix[0]; 
            int s = pix[1]; 
            int v = pix[2];  
            if (h >= 20 && h <= 35 && s > 80 && v > 120) {
                bananaYellowCount++;
                yellowCenterX += x;
                yellowCenterY += y;
            } 
            if (h >= 35 && h <= 85 && s > 40 && v > 40) {
                greenCount++;
            } 
            if (h >= 10 && h <= 25 && s > 30 && s < 150 && v > 30 && v < 150) {
                brownCount++;
            } 
            if (s < 30 && v > 200) {
                whiteCount++;
            } 
            if (v < 50) {
                darkCount++;
            }
        }
    } 
    // Ratios
    float bananaYellowRatio = (float)bananaYellowCount / totalPixels;
    float greenRatio = (float)greenCount / totalPixels;
    float brownRatio = (float)brownCount / totalPixels;
    float whiteRatio = (float)whiteCount / totalPixels;
    float darkRatio = (float)darkCount / totalPixels; 
    // Yellow blob center 
    float yellowCenterXNorm = 0.5f, yellowCenterYNorm = 0.5f;
    if (bananaYellowCount > 0) {
        yellowCenterXNorm = (yellowCenterX / bananaYellowCount) / img.cols;
        yellowCenterYNorm = (yellowCenterY / bananaYellowCount) / img.rows;
    } 
    // Texture (bananas are relatively smooth)
    cv::Mat gray;
    cv::cvtColor(img, gray, cv::COLOR_BGR2GRAY);
    cv::Mat sobelX, sobelY, mag;
    cv::Sobel(gray, sobelX, CV_32F, 1, 0, 3);
    cv::Sobel(gray, sobelY, CV_32F, 0, 1, 3);
    cv::magnitude(sobelX, sobelY, mag); 
    cv::Scalar meanMag, stdMag;
    cv::meanStdDev(mag, meanMag, stdMag);
    float textureMean = meanMag[0] / 255.0f;  
    feat.push_back(bananaYellowRatio * 10.0f);
    feat.push_back(greenRatio);
    feat.push_back(brownRatio);
    feat.push_back(whiteRatio);
    feat.push_back(darkRatio);
    feat.push_back(yellowCenterXNorm);
    feat.push_back(yellowCenterYNorm);
    feat.push_back(textureMean);  
    float bananaScore = bananaYellowRatio * 20.0f + greenRatio * 2.0f;
    feat.push_back(bananaScore); 
    return feat;
} 
// Extension: Banana finder with spatial variance 
std::vector<float> extractBananaFeature(const cv::Mat &img) {
    cv::Mat hsv;
    cv::cvtColor(img, hsv, cv::COLOR_BGR2HSV); 
    std::vector<float> feat;
    int totalPixels = img.rows * img.cols; 
    int bananaYellowCount = 0;
    int greenCount = 0;
    int brownCount = 0;
    int whiteCount = 0;
    int darkCount = 0;
    float yellowCenterX = 0, yellowCenterY = 0;
    std::vector<int> yellowXs, yellowYs; 
    for (int y = 0; y < hsv.rows; y++) {
        for (int x = 0; x < hsv.cols; x++) {
            cv::Vec3b pix = hsv.at<cv::Vec3b>(y, x);
            int h = pix[0];
            int s = pix[1];
            int v = pix[2]; 
            if (h >= 20 && h <= 35 && s > 80 && v > 120) {
                bananaYellowCount++;
                yellowCenterX += x;
                yellowCenterY += y;
                yellowXs.push_back(x);
                yellowYs.push_back(y);
            } 
            if (h >= 35 && h <= 85 && s > 40 && v > 40) {
                greenCount++;
            } 
            if (h >= 10 && h <= 25 && s > 30 && s < 150 && v > 30 && v < 150) {
                brownCount++;
            } 
            if (s < 30 && v > 200) {
                whiteCount++;
            } 
            if (v < 50) {
                darkCount++;
            }
        }
    } 
    float bananaYellowRatio = (float)bananaYellowCount / totalPixels;
    float greenRatio = (float)greenCount / totalPixels;
    float brownRatio = (float)brownCount / totalPixels;
    float whiteRatio = (float)whiteCount / totalPixels;
    float darkRatio = (float)darkCount / totalPixels; 
    float yellowCenterXNorm = 0.5f, yellowCenterYNorm = 0.5f;
    if (bananaYellowCount > 0) {
        yellowCenterXNorm = (yellowCenterX / bananaYellowCount) / img.cols;
        yellowCenterYNorm = (yellowCenterY / bananaYellowCount) / img.rows;
    } 
    float yellowVarX = 0, yellowVarY = 0;
    if (bananaYellowCount > 10) {
        float meanX = yellowCenterX / bananaYellowCount;
        float meanY = yellowCenterY / bananaYellowCount;
        for (size_t i = 0; i < yellowXs.size(); i++) {
            yellowVarX += (yellowXs[i] - meanX) * (yellowXs[i] - meanX);
            yellowVarY += (yellowYs[i] - meanY) * (yellowYs[i] - meanY);
        }
        yellowVarX = sqrt(yellowVarX / bananaYellowCount) / img.cols;
        yellowVarY = sqrt(yellowVarY / bananaYellowCount) / img.rows;
    } 
    feat.push_back(bananaYellowRatio * 10.0f);  
    feat.push_back(greenRatio);
    feat.push_back(brownRatio);
    feat.push_back(whiteRatio);
    feat.push_back(darkRatio);
    feat.push_back(yellowCenterXNorm);
    feat.push_back(yellowCenterYNorm);
    feat.push_back(yellowVarX * 0.5f);  
    feat.push_back(yellowVarY * 0.5f); 
    feat.push_back(bananaYellowRatio * 20.0f + greenRatio * 2.0f);  
    return feat;
} 
// Extension: Blue trash can 
std::vector<float> extractBlueTrashCanFeature(const cv::Mat &img) {
    cv::Mat hsv;
    cv::cvtColor(img, hsv, cv::COLOR_BGR2HSV); 
    std::vector<float> feat;
    int totalPixels = img.rows * img.cols; 
    int blueCount = 0;
    float blueCenterX = 0, blueCenterY = 0;  
    for (int y = 0; y < hsv.rows; y++) {
        for (int x = 0; x < hsv.cols; x++) {
            cv::Vec3b pix = hsv.at<cv::Vec3b>(y, x);
            int h = pix[0];
            int s = pix[1];
            int v = pix[2]; 
            if (h >= 105 && h <= 120 && s > 150 && v > 80) {
                blueCount++;
                blueCenterX += x;
                blueCenterY += y;
            }
        }
    } 
    float blueRatio = (float)blueCount / totalPixels; 
    float cx = 0.5f, cy = 0.5f;
    if (blueCount > 0) {
        cx = (blueCenterX / blueCount) / img.cols;
        cy = (blueCenterY / blueCount) / img.rows;
    } 
    feat.push_back(blueRatio * 10.0f);
    feat.push_back(cx);
    feat.push_back(cy); 
    int bins = 8;
    std::vector<float> hsHist(bins * bins, 0.0f);
    int histCount = 0; 
    for (int y = 0; y < hsv.rows; y++) {
        for (int x = 0; x < hsv.cols; x++) {
            cv::Vec3b pix = hsv.at<cv::Vec3b>(y, x);
            int h = pix[0];
            int s = pix[1];
            int v = pix[2];  
            if (h >= 90 && h <= 130 && s > 50) {
                int hBin = std::min(h * bins / 180, bins - 1);
                int sBin = std::min(s * bins / 256, bins - 1);
                hsHist[hBin * bins + sBin] += 1.0f;
                histCount++;
            }
        }
    }  
    if (histCount > 0) {
        for (int i = 0; i < bins * bins; i++) {
            hsHist[i] /= histCount;
        }
    } 
    for (int i = 0; i < bins * bins; i++) {
        feat.push_back(hsHist[i]);
    } 
    return feat;
}
// Extension: Face-based matching 
std::vector<float> extractFaceFeature(const cv::Mat &img, cv::CascadeClassifier &faceCascade) {
    std::vector<float> feat; 
    cv::Mat gray;
    cv::cvtColor(img, gray, cv::COLOR_BGR2GRAY);  
    std::vector<cv::Rect> faces;
    faceCascade.detectMultiScale(gray, faces, 1.1, 3, 0, cv::Size(30, 30)); 
    int numFaces = faces.size(); 
    if (numFaces > 0) {
        feat.push_back(1.0f);  
        cv::Rect face = faces[0];
        for (size_t i = 1; i < faces.size(); i++) {
            if (faces[i].width * faces[i].height > face.width * face.height) {
                face = faces[i];
            }
        } 
        float cx = (face.x + face.width / 2.0f) / img.cols;
        float cy = (face.y + face.height / 2.0f) / img.rows;
        float w = (float)face.width / img.cols;
        float h = (float)face.height / img.rows; 
        feat.push_back(cx);
        feat.push_back(cy);
        feat.push_back(w);
        feat.push_back(h);  
        cv::Mat faceROI = img(face);
        cv::Mat faceHSV;
        cv::cvtColor(faceROI, faceHSV, cv::COLOR_BGR2HSV); 
        int bins = 8;
        std::vector<float> hsHist(bins * bins, 0.0f);
        int total = faceROI.rows * faceROI.cols; 
        for (int y = 0; y < faceHSV.rows; y++) {
            for (int x = 0; x < faceHSV.cols; x++) {
                cv::Vec3b pix = faceHSV.at<cv::Vec3b>(y, x);
                int hBin = std::min(pix[0] * bins / 180, bins - 1);
                int sBin = std::min(pix[1] * bins / 256, bins - 1);
                hsHist[hBin * bins + sBin] += 1.0f;
            }
        } 
        for (int i = 0; i < bins * bins; i++) {
            feat.push_back(hsHist[i] / total);
        } 
    } else { 
        feat.push_back(-1.0f);
        feat.push_back(-1.0f);
        feat.push_back(-1.0f);
        feat.push_back(-1.0f);
        feat.push_back(-1.0f); 
        for (int i = 0; i < 64; i++) {
            feat.push_back(0.0f);
        }
    } 
    return feat;
} 
// Extension: Edge density feature 
std::vector<float> extractEdgeDensityFeature(const cv::Mat &img) {
    std::vector<float> feat; 
    cv::Mat gray, edges;
    cv::cvtColor(img, gray, cv::COLOR_BGR2GRAY);
    cv::GaussianBlur(gray, gray, cv::Size(3, 3), 0);
    cv::Canny(gray, edges, 50, 150);  
    int gridSize = 4;
    int cellW = img.cols / gridSize;
    int cellH = img.rows / gridSize; 
    for (int gy = 0; gy < gridSize; gy++) {
        for (int gx = 0; gx < gridSize; gx++) {
            int startX = gx * cellW;
            int startY = gy * cellH; 
            int edgeCount = 0;
            for (int y = startY; y < startY + cellH && y < edges.rows; y++) {
                for (int x = startX; x < startX + cellW && x < edges.cols; x++) {
                    if (edges.at<uchar>(y, x) > 0) {
                        edgeCount++;
                    }
                }
            } 
            float density = (float)edgeCount / (cellW * cellH);
            feat.push_back(density);
        }
    } 
    int totalEdges = cv::countNonZero(edges);
    float totalDensity = (float)totalEdges / (img.rows * img.cols);
    feat.push_back(totalDensity); 
    return feat;
} 
// Chi-square distance 
double computeChiSquareDistance(const std::vector<float> &h1, const std::vector<float> &h2) {
    if (h1.size() != h2.size()) return 1e9; 
    double dist = 0.0;
    for (size_t i = 0; i < h1.size(); i++) {
        float sum = h1[i] + h2[i];
        if (sum > 0.0001f) {
            float diff = h1[i] - h2[i];
            dist += (diff * diff) / sum;
        }
    }
    return dist / 2.0;
} 
// Extension: Dominant color feature 
std::vector<float> extractDominantColorFeature(const cv::Mat &img) {
    std::vector<float> feat;  
    int bins = 4;
    std::vector<int> colorCounts(bins * bins * bins, 0);
    std::vector<float> colorSumR(bins * bins * bins, 0);
    std::vector<float> colorSumG(bins * bins * bins, 0);
    std::vector<float> colorSumB(bins * bins * bins, 0); 
    for (int y = 0; y < img.rows; y++) {
        for (int x = 0; x < img.cols; x++) {
            cv::Vec3b pix = img.at<cv::Vec3b>(y, x);
            int rBin = std::min(pix[2] * bins / 256, bins - 1);
            int gBin = std::min(pix[1] * bins / 256, bins - 1);
            int bBin = std::min(pix[0] * bins / 256, bins - 1);
            int idx = rBin * bins * bins + gBin * bins + bBin;
            colorCounts[idx]++;
            colorSumR[idx] += pix[2];
            colorSumG[idx] += pix[1];
            colorSumB[idx] += pix[0];
        }
    } 
    std::vector<std::pair<int, int>> sorted; 
    for (int i = 0; i < bins * bins * bins; i++) {
        sorted.push_back({colorCounts[i], i});
    }
    std::sort(sorted.begin(), sorted.end(), [](auto &a, auto &b) {
        return a.first > b.first;
    }); 
    int totalPixels = img.rows * img.cols; 
    for (int i = 0; i < 3; i++) {
        int idx = sorted[i].second;
        int count = sorted[i].first; 
        if (count > 0) {
            feat.push_back(colorSumR[idx] / count / 255.0f);
            feat.push_back(colorSumG[idx] / count / 255.0f);
            feat.push_back(colorSumB[idx] / count / 255.0f);
            feat.push_back((float)count / totalPixels);
        } else {
            feat.push_back(0); feat.push_back(0); feat.push_back(0); feat.push_back(0);
        }
    } 
    return feat; 
} 
// Extension: Aspect ratio and composition 
std::vector<float> extractCompositionFeature(const cv::Mat &img) {
    std::vector<float> feat; 
    float aspectRatio = (float)img.cols / img.rows;
    feat.push_back(aspectRatio); 
    cv::Mat gray;
    cv::cvtColor(img, gray, cv::COLOR_BGR2GRAY); 
    int w = img.cols;
    int h = img.rows; 
    for (int gy = 0; gy < 3; gy++) {
        for (int gx = 0; gx < 3; gx++) {
            int x1 = gx * w / 3;
            int x2 = (gx + 1) * w / 3;
            int y1 = gy * h / 3;
            int y2 = (gy + 1) * h / 3; 
            cv::Mat region = gray(cv::Range(y1, y2), cv::Range(x1, x2));
            cv::Scalar mean = cv::mean(region);
            feat.push_back(mean[0] / 255.0f);
        }
    } 
    cv::Mat hsv;
    cv::cvtColor(img, hsv, cv::COLOR_BGR2HSV);
    cv::Scalar meanHSV, stdHSV;
    cv::meanStdDev(hsv, meanHSV, stdHSV);
    feat.push_back(meanHSV[1] / 255.0f);  
    feat.push_back(stdHSV[0] / 90.0f); 
    return feat; 
} 
double computeSSD(const std::vector<float> &f1, const std::vector<float> &f2) {
    if (f1.size() != f2.size()) return 1e9; 
    double sum = 0.0;
    for (size_t i = 0; i < f1.size(); i++) {
        double diff = f1[i] - f2[i];
        sum += diff * diff;
    }
    return sum;
}   
double computeHistogramIntersection(const std::vector<float> &h1, const std::vector<float> &h2) {
    if (h1.size() != h2.size()) return 1.0; 
    double intersection = 0.0;
    for (size_t i = 0; i < h1.size(); i++) {
        intersection += std::min(h1[i], h2[i]);
    }  
    return 1.0 - intersection;
} 
double computeMultiHistogramDistance(const std::vector<float> &f1, const std::vector<float> &f2) {
    if (f1.size() != f2.size()) return 3.0; 
    size_t histSize = f1.size() / 3; 
    double topIntersection = 0.0;
    double midIntersection = 0.0;
    double botIntersection = 0.0; 
    for (size_t i = 0; i < histSize; i++) {
        topIntersection += std::min(f1[i], f2[i]);
    }
    for (size_t i = histSize; i < 2 * histSize; i++) {
        midIntersection += std::min(f1[i], f2[i]);
    }
    for (size_t i = 2 * histSize; i < 3 * histSize; i++) {
        botIntersection += std::min(f1[i], f2[i]);
    } 
    // Convert to distances
    double topDist = 1.0 - topIntersection;
    double midDist = 1.0 - midIntersection;
    double botDist = 1.0 - botIntersection; 
    double weightedDist = 0.2 * topDist + 0.4 * midDist + 0.4 * botDist; 
    return weightedDist;
} 
double computeTextureColorDistance(const std::vector<float> &f1, const std::vector<float> &f2) {
    if (f1.size() != f2.size()) return 2.0; 
    size_t colorSize = 512;
    size_t sobelSize = 256;
    size_t gaborSize = 24;
    size_t glcmSize = 16;
    size_t fourierSize = 256;
    size_t lawsSize = 18; 
    size_t sobelStart = colorSize;
    size_t gaborStart = sobelStart + sobelSize;
    size_t glcmStart = gaborStart + gaborSize;
    size_t fourierStart = glcmStart + glcmSize;
    size_t lawsStart = fourierStart + fourierSize; 
    double colorIntersection = 0.0;
    for (size_t i = 0; i < colorSize; i++) {
        colorIntersection += std::min(f1[i], f2[i]);
    }
    double colorDist = 1.0 - colorIntersection; 
    double sobelIntersection = 0.0;
    for (size_t i = sobelStart; i < sobelStart + sobelSize; i++) {
        sobelIntersection += std::min(f1[i], f2[i]);
    }
    double sobelDist = 1.0 - sobelIntersection; 
    double gaborSSD = 0.0;
    for (size_t i = gaborStart; i < gaborStart + gaborSize; i++) {
        double diff = f1[i] - f2[i];
        gaborSSD += diff * diff;
    }
    double gaborDist = std::min(gaborSSD / gaborSize, 1.0); 
    double glcmSSD = 0.0;
    for (size_t i = glcmStart; i < glcmStart + glcmSize; i++) {
        double diff = f1[i] - f2[i];
        glcmSSD += diff * diff;
    }
    double glcmDist = std::min(glcmSSD / glcmSize, 1.0); 
    double fourierSSD = 0.0;
    for (size_t i = fourierStart; i < fourierStart + fourierSize; i++) {
        double diff = f1[i] - f2[i];
        fourierSSD += diff * diff;
    }
    double fourierDist = std::min(fourierSSD / fourierSize, 1.0); 
    double lawsSSD = 0.0;
    for (size_t i = lawsStart; i < lawsStart + lawsSize; i++) {
        double diff = f1[i] - f2[i];
        lawsSSD += diff * diff;
    }
    double lawsDist = std::min(lawsSSD / lawsSize, 1.0); 
    double textureDist = (sobelDist + gaborDist + glcmDist + fourierDist + lawsDist) / 5.0; 
    return 0.5 * colorDist + 0.5 * textureDist;
}  
double computeCosineDistance(const std::vector<float> &v1, const std::vector<float> &v2) {
    if (v1.size() != v2.size()) return 2.0; 
    double dot = 0.0;
    double norm1 = 0.0;
    double norm2 = 0.0; 
    for (size_t i = 0; i < v1.size(); i++) {
        dot += v1[i] * v2[i];
        norm1 += v1[i] * v1[i];
        norm2 += v2[i] * v2[i];
    } 
    norm1 = sqrt(norm1);
    norm2 = sqrt(norm2); 
    if (norm1 < 1e-10 || norm2 < 1e-10) return 2.0; 
    double cosSim = dot / (norm1 * norm2);
    return 1.0 - cosSim;
} 
int getImageFiles(const std::string &dirname, std::vector<std::string> &files) {
    DIR *dir;
    struct dirent *entry; 
    dir = opendir(dirname.c_str());
    if (dir == NULL) {
        return -1;
    } 
    while ((entry = readdir(dir)) != NULL) {
        std::string name = entry->d_name; 
        if (name == "." || name == "..") continue; 
        if (strstr(entry->d_name, ".jpg") ||
            strstr(entry->d_name, ".png") ||
            strstr(entry->d_name, ".ppm") ||
            strstr(entry->d_name, ".tif")) {
            files.push_back(dirname + "/" + name);
        }
    } 
    closedir(dir); 
    std::sort(files.begin(), files.end()); 
    return 0;
} 
std::vector<MatchResult> findTopMatches(
    const std::vector<float> &targetFeature,
    const std::vector<char *> &filenames,
    const std::vector<std::vector<float>> &features,
    int N,
    double (*distFunc)(const std::vector<float>&, const std::vector<float>&)) { 
    std::vector<MatchResult> results; 
    for (size_t i = 0; i < filenames.size(); i++) {
        MatchResult m;
        m.filename = std::string(filenames[i]);
        m.distance = distFunc(targetFeature, features[i]);
        results.push_back(m);
    } 
    // sort by distance
    std::sort(results.begin(), results.end(), compareMatches);  
    if ((int)results.size() > N) {
        results.resize(N);
    } 
    return results;
} 
std::vector<MatchResult> findTopMatchesStr(
    const std::vector<float> &targetFeature,
    const std::vector<std::string> &filenames,
    const std::vector<std::vector<float>> &features,
    int N,
    double (*distFunc)(const std::vector<float>&, const std::vector<float>&)) { 
    std::vector<MatchResult> results; 
    for (size_t i = 0; i < filenames.size(); i++) {
        MatchResult m;
        m.filename = filenames[i];
        m.distance = distFunc(targetFeature, features[i]);
        results.push_back(m);
    } 
    std::sort(results.begin(), results.end(), compareMatches); 
    if ((int)results.size() > N) {
        results.resize(N);
    } 
    return results;
} 
// live DNN embedding
std::vector<float> extractDNNEmbedding(const cv::Mat &img, cv::dnn::Net &net) {
    std::vector<float> emb;
    if (net.empty() || img.empty()) return emb;
    cv::Mat blob;
    cv::dnn::blobFromImage(img, blob, (1.0/255.0)*(1/0.226), cv::Size(224,224), cv::Scalar(124,116,104), true, false, CV_32F);
    net.setInput(blob);
    cv::Mat out = net.forward("resnetv22_flatten0_reshape0");
    for (int i = 0; i < out.cols; i++) emb.push_back(out.at<float>(0,i));
    return emb;
}
