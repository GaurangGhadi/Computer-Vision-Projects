/*
 * filters.cpp
 * Gaurang Ghadi 
 * Jan 2026
 * CS 5330 Project 1 
 * filter functions
 */
#include "filters.h"
using namespace cv;
using namespace std;
// custom greyscale - inverted red
int greyscale(Mat &src, Mat &dst) {
    dst.create(src.size(), CV_8UC3);
    for(int i = 0; i < src.rows; i++) {
        Vec3b *sptr = src.ptr<Vec3b>(i);
        Vec3b *dptr = dst.ptr<Vec3b>(i);
        for(int j = 0; j < src.cols; j++) {
            uchar g = 255 - sptr[j][2];
            dptr[j] = Vec3b(g, g, g);
        }
    }
    return 0;
}
// sepia tone
int sepia(Mat &src, Mat &dst) {
    dst.create(src.size(), CV_8UC3);
    for(int i = 0; i < src.rows; i++) {
        Vec3b *sptr = src.ptr<Vec3b>(i);
        Vec3b *dptr = dst.ptr<Vec3b>(i);
        for(int j = 0; j < src.cols; j++) {
            int b = sptr[j][0], g = sptr[j][1], r = sptr[j][2];
            int nr = 0.393*r + 0.769*g + 0.189*b;
            int ng = 0.349*r + 0.686*g + 0.168*b;
            int nb = 0.272*r + 0.534*g + 0.131*b;
            dptr[j][2] = nr > 255 ? 255 : nr;
            dptr[j][1] = ng > 255 ? 255 : ng;
            dptr[j][0] = nb > 255 ? 255 : nb;
        }
    }
    return 0;
}
// naive 5x5 blur - slow
int blur5x5_1(Mat &src, Mat &dst) {
    dst = src.clone();
    // gaussian kernel
    int kern[5][5] = {
        {1, 2, 4, 2, 1},
        {2, 4, 8, 4, 2},
        {4, 8, 16, 8, 4},
        {2, 4, 8, 4, 2},
        {1, 2, 4, 2, 1}
    };
    for(int i = 2; i < src.rows - 2; i++) {
        for(int j = 2; j < src.cols - 2; j++) {
            int sb = 0, sg = 0, sr = 0;
            for(int ki = -2; ki <= 2; ki++) {
                for(int kj = -2; kj <= 2; kj++) {
                    Vec3b p = src.at<Vec3b>(i + ki, j + kj);
                    int w = kern[ki + 2][kj + 2];
                    sb += p[0] * w;
                    sg += p[1] * w;
                    sr += p[2] * w;
                }
            }
            dst.at<Vec3b>(i, j) = Vec3b(sb/100, sg/100, sr/100);
        }
    }
    return 0;
}
// fast separable blur
int blur5x5_2(Mat &src, Mat &dst) {
    Mat tmp(src.size(), CV_8UC3);
    dst.create(src.size(), CV_8UC3); 
    // 1D kernel
    int k[5] = {1, 2, 4, 2, 1};
    // horizontal
    for(int i = 0; i < src.rows; i++) {
        Vec3b *srow = src.ptr<Vec3b>(i);
        Vec3b *trow = tmp.ptr<Vec3b>(i);
        for(int j = 2; j < src.cols - 2; j++) {
            int b = 0, g = 0, r = 0;
            for(int m = -2; m <= 2; m++) {
                b += srow[j+m][0] * k[m+2];
                g += srow[j+m][1] * k[m+2];
                r += srow[j+m][2] * k[m+2];
            }
            trow[j] = Vec3b(b/10, g/10, r/10);
        }
    }
    // vertical
    for(int i = 2; i < src.rows - 2; i++) {
        Vec3b *drow = dst.ptr<Vec3b>(i);
        for(int j = 0; j < src.cols; j++) {
            int b = 0, g = 0, r = 0;
            for(int m = -2; m <= 2; m++) {
                Vec3b *trow = tmp.ptr<Vec3b>(i+m);
                b += trow[j][0] * k[m+2];
                g += trow[j][1] * k[m+2];
                r += trow[j][2] * k[m+2];
            }
            drow[j] = Vec3b(b/10, g/10, r/10);
        }
    }
    return 0;
}
// sobel x - vertical edges
int sobelX3x3(Mat &src, Mat3s &dst) {
    Mat grey;
    cvtColor(src, grey, COLOR_BGR2GRAY);
    dst.create(src.size());
    Mat tmp(src.size(), CV_16SC3);
    // horizontal [-1,0,1]
    for(int i = 0; i < grey.rows; i++) {
        for(int j = 1; j < grey.cols - 1; j++) {
            short v = -grey.at<uchar>(i, j-1) + grey.at<uchar>(i, j+1);
            tmp.at<Vec3s>(i, j) = Vec3s(v, v, v);
        }
    }
    // vertical [1,2,1]
    for(int i = 1; i < grey.rows - 1; i++) {
        for(int j = 0; j < grey.cols; j++) {
            short v = tmp.at<Vec3s>(i-1, j)[0] + 2*tmp.at<Vec3s>(i, j)[0] + tmp.at<Vec3s>(i+1, j)[0];
            dst.at<Vec3s>(i, j) = Vec3s(v, v, v);
        }
    }
    return 0;
}
// sobel y - horizontal edges
int sobelY3x3(Mat &src, Mat3s &dst) {
    Mat grey;
    cvtColor(src, grey, COLOR_BGR2GRAY);
    dst.create(src.size());
    Mat tmp(src.size(), CV_16SC3);
    // horizontal [1,2,1]
    for(int i = 0; i < grey.rows; i++) {
        for(int j = 1; j < grey.cols - 1; j++) {
            short v = grey.at<uchar>(i, j-1) + 2*grey.at<uchar>(i, j) + grey.at<uchar>(i, j+1);
            tmp.at<Vec3s>(i, j) = Vec3s(v, v, v);
        }
    }
    // vertical [-1,0,1]
    for(int i = 1; i < grey.rows - 1; i++) {
        for(int j = 0; j < grey.cols; j++) {
            short v = -tmp.at<Vec3s>(i-1, j)[0] + tmp.at<Vec3s>(i+1, j)[0];
            dst.at<Vec3s>(i, j) = Vec3s(v, v, v);
        }
    }
    return 0;
}
// gradient magnitude
int magnitude(Mat3s &sx, Mat3s &sy, Mat &dst) {
    dst.create(sx.size(), CV_8UC3);
    for(int i = 0; i < sx.rows; i++) {
        Vec3s *xrow = sx.ptr<Vec3s>(i);
        Vec3s *yrow = sy.ptr<Vec3s>(i);
        Vec3b *drow = dst.ptr<Vec3b>(i);
        for(int j = 0; j < sx.cols; j++) {
            for(int c = 0; c < 3; c++) {
                float m = sqrt(xrow[j][c]*xrow[j][c] + yrow[j][c]*yrow[j][c]);
                drow[j][c] = m > 255 ? 255 : (uchar)m;
            }
        }
    }
    return 0;
}
// blur then quantize
int blurQuantize(Mat &src, Mat &dst, int levels) {
    Mat blr;
    blur5x5_2(src, blr);
    dst.create(src.size(), CV_8UC3);
    int bkt = 255 / levels;
    for(int i = 0; i < blr.rows; i++) {
        Vec3b *srow = blr.ptr<Vec3b>(i);
        Vec3b *drow = dst.ptr<Vec3b>(i);
        for(int j = 0; j < blr.cols; j++) {
            for(int c = 0; c < 3; c++) {
                drow[j][c] = (srow[j][c] / bkt) * bkt;
            }
        }
    }
    return 0;
}
// emboss effect
int emboss(Mat &src, Mat &dst) {
    dst.create(src.size(), CV_8UC3);
    for(int i = 1; i < src.rows - 1; i++) {
        for(int j = 1; j < src.cols - 1; j++) {
            for(int c = 0; c < 3; c++) {
                int v = -2*src.at<Vec3b>(i-1,j-1)[c] - src.at<Vec3b>(i-1,j)[c]
                        - src.at<Vec3b>(i,j-1)[c] + src.at<Vec3b>(i,j)[c]
                        + src.at<Vec3b>(i,j+1)[c] + src.at<Vec3b>(i+1,j)[c]
                        + 2*src.at<Vec3b>(i+1,j+1)[c];
                v += 128;
                if(v < 0) v = 0;
                if(v > 255) v = 255;
                dst.at<Vec3b>(i,j)[c] = v;
            }
        }
    }
    return 0;
}
// negative
int negative(Mat &src, Mat &dst) {
    dst.create(src.size(), CV_8UC3);
    for(int i = 0; i < src.rows; i++) {
        Vec3b *srow = src.ptr<Vec3b>(i);
        Vec3b *drow = dst.ptr<Vec3b>(i);
        for(int j = 0; j < src.cols; j++) {
            drow[j][0] = 255 - srow[j][0];
            drow[j][1] = 255 - srow[j][1];
            drow[j][2] = 255 - srow[j][2];
        }
    }
    return 0;
}
// brightness
int adjustBrightness(Mat &src, Mat &dst, int val) {
    dst.create(src.size(), CV_8UC3);
    for(int i = 0; i < src.rows; i++) {
        Vec3b *srow = src.ptr<Vec3b>(i);
        Vec3b *drow = dst.ptr<Vec3b>(i);
        for(int j = 0; j < src.cols; j++) {
            for(int c = 0; c < 3; c++) {
                int nv = srow[j][c] + val;
                if(nv < 0) nv = 0;
                if(nv > 255) nv = 255;
                drow[j][c] = nv;
            }
        }
    }
    return 0;
}
