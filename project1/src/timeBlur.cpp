/*
 * timeBlur.cpp
 * Author: Gaurang
 * Date: January 2026
 * Purpose: Performance comparison between naive and separable 5x5 blur.
 *          Task 6 requires timing both implementations.
 * 
 * Compilation:
 *   g++ -o timeBlur timeBlur.cpp filter.cpp -I../include \
 *       `pkg-config --cflags --libs opencv4` -O2
 * 
 * Usage:
 *   ./timeBlur <image_path>
 *   ./timeBlur ../data/test.jpg
 */

#include <opencv2/opencv.hpp>
#include <iostream>
#include <chrono>
#include <iomanip>
#include "filter.h"

// Number of iterations for timing
const int NUM_ITERATIONS = 100;

int main(int argc, char *argv[]) {
    // Check arguments
    if (argc < 2) {
        std::cout << "Usage: " << argv[0] << " <image_path>" << std::endl;
        return -1;
    }
    
    // Load image
    cv::Mat image = cv::imread(argv[1]);
    if (image.empty()) {
        std::cerr << "Error: Could not load image: " << argv[1] << std::endl;
        return -1;
    }
    
    std::cout << "Image loaded: " << image.cols << " x " << image.rows << std::endl;
    std::cout << "Running " << NUM_ITERATIONS << " iterations for each method..." << std::endl;
    std::cout << std::endl;
    
    cv::Mat output1, output2;
    
    // ============ Time naive blur (blur5x5_1) ============
    auto start1 = std::chrono::high_resolution_clock::now();
    
    for (int i = 0; i < NUM_ITERATIONS; i++) {
        blur5x5_1(image, output1);
    }
    
    auto end1 = std::chrono::high_resolution_clock::now();
    auto duration1 = std::chrono::duration_cast<std::chrono::microseconds>(end1 - start1);
    double avgTime1 = duration1.count() / static_cast<double>(NUM_ITERATIONS) / 1000.0;
    
    // ============ Time separable blur (blur5x5_2) ============
    auto start2 = std::chrono::high_resolution_clock::now();
    
    for (int i = 0; i < NUM_ITERATIONS; i++) {
        blur5x5_2(image, output2);
    }
    
    auto end2 = std::chrono::high_resolution_clock::now();
    auto duration2 = std::chrono::duration_cast<std::chrono::microseconds>(end2 - start2);
    double avgTime2 = duration2.count() / static_cast<double>(NUM_ITERATIONS) / 1000.0;
    
    // ============ Print Results ============
    std::cout << "=== Timing Results ===" << std::endl;
    std::cout << std::fixed << std::setprecision(3);
    std::cout << "Naive blur (blur5x5_1):     " << avgTime1 << " ms average" << std::endl;
    std::cout << "Separable blur (blur5x5_2): " << avgTime2 << " ms average" << std::endl;
    std::cout << std::endl;
    
    double speedup = avgTime1 / avgTime2;
    std::cout << "Speedup: " << std::setprecision(2) << speedup << "x faster" << std::endl;
    
    // ============ Verify outputs are similar ============
    cv::Mat diff;
    cv::absdiff(output1, output2, diff);
    cv::Scalar meanDiff = cv::mean(diff);
    std::cout << std::endl;
    std::cout << "Output difference (mean absolute): " 
              << std::setprecision(4) << (meanDiff[0] + meanDiff[1] + meanDiff[2]) / 3.0 
              << std::endl;
    std::cout << "(Small difference is due to integer rounding in intermediate steps)" << std::endl;
    
    // ============ Save outputs for comparison ============
    cv::imwrite("blur_naive.png", output1);
    cv::imwrite("blur_separable.png", output2);
    std::cout << std::endl;
    std::cout << "Saved: blur_naive.png and blur_separable.png" << std::endl;
    
    // ============ Display side by side ============
    cv::Mat combined;
    cv::hconcat(output1, output2, combined);
    
    // Add labels
    cv::putText(combined, "Naive", cv::Point(10, 30), 
               cv::FONT_HERSHEY_SIMPLEX, 1.0, cv::Scalar(0, 255, 0), 2);
    cv::putText(combined, "Separable", cv::Point(image.cols + 10, 30), 
               cv::FONT_HERSHEY_SIMPLEX, 1.0, cv::Scalar(0, 255, 0), 2);
    
    cv::namedWindow("Blur Comparison", cv::WINDOW_NORMAL);
    cv::imshow("Blur Comparison", combined);
    std::cout << "Press any key to close..." << std::endl;
    cv::waitKey(0);
    
    return 0;
}

/*
 * EXPECTED RESULTS:
 * 
 * The separable filter should be approximately 2-3x faster than the naive implementation.
 * 
 * Theoretical analysis:
 * - Naive: For each pixel, 25 multiplications (5x5 kernel)
 * - Separable: For each pixel, 10 multiplications (5 horizontal + 5 vertical)
 * - Theoretical speedup: 25/10 = 2.5x
 * 
 * Actual speedup may vary due to:
 * - Memory access patterns (cache efficiency)
 * - Compiler optimizations
 * - CPU architecture
 * 
 * The naive implementation uses at() which has bounds checking overhead.
 * The separable implementation uses pointer arithmetic which is faster.
 * 
 * For your report:
 * - Include the timing numbers for your test image
 * - Mention the speedup factor
 * - Explain why separable filters are faster (fewer operations, better cache usage)
 */
