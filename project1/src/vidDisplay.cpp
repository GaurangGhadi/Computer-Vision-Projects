/*
 * vidDisplay.cpp
 * Gaurang Ghadi
 * Jan 2026 
 * CS 5330 Project 1 
 * video display with filters
 */
#include <opencv2/opencv.hpp>
#include <iostream>
#include <chrono>
#include "filters.h"
#include "faceDetect.h"
#include "DA2Network.hpp"
using namespace std;
using namespace cv;
enum Mode { COLOR, GREY_CV, GREY_CUSTOM, SEPIA, BLUR1, BLUR2, SOBELX, SOBELY, 
            MAG, BLURQUANT, FACES, DEPTH, FACE_DEPTH, EMBOSS, NEGATIVE, BRIGHT, BOKEH, FOG };
string modeName(Mode m) {
    switch(m) {
        case COLOR: return "Color (Original)";
        case GREY_CV: return "Greyscale (OpenCV)";
        case GREY_CUSTOM: return "Greyscale (Custom)";
        case SEPIA: return "Sepia Tone";
        case BLUR1: return "Blur 5x5 (Naive)";
        case BLUR2: return "Blur 5x5 (Separable)";
        case SOBELX: return "Sobel X (Vertical Edges)";
        case SOBELY: return "Sobel Y (Horizontal Edges)";
        case MAG: return "Gradient Magnitude";
        case BLURQUANT: return "Blur + Quantize";
        case FACES: return "Face Detection";
        case DEPTH: return "Depth Estimation (DA2)";
        case FACE_DEPTH: return "Face + Depth Distance";
        case EMBOSS: return "Emboss";
        case NEGATIVE: return "Negative/Invert";
        case BRIGHT: return "Brightness Adjust";
        case BOKEH: return "Bokeh (Depth Background Blur)";
        case FOG: return "Fog Effect (Depth-based)";
        default: return "Unknown";
    }
}
// get avg depth in a region
double avgDepth(Mat &dmap, Rect &r) {
    Rect safe = r & Rect(0, 0, dmap.cols, dmap.rows);
    if(safe.width <= 0 || safe.height <= 0) return -1;
    return mean(dmap(safe))[0];
}
// convert depth value to string
string depthToStr(double d) {
    if(d > 200) return "Very Close";
    if(d > 150) return "Close";
    if(d > 100) return "Medium";
    if(d > 50) return "Far";
    return "Very Far";
}
// bokeh - blur background keep foreground sharp
Mat bokehEffect(Mat &frame, Mat &dmap, int thresh) {
    Mat mask;
    threshold(dmap, mask, thresh, 255, THRESH_BINARY);
    GaussianBlur(mask, mask, Size(21,21), 0);
    Mat mask3;
    cvtColor(mask, mask3, COLOR_GRAY2BGR);
    mask3.convertTo(mask3, CV_32F, 1.0/255.0);
    Mat blurred;
    GaussianBlur(frame, blurred, Size(31,31), 0);
    GaussianBlur(blurred, blurred, Size(31,31), 0);
    Mat framef, blurf;
    frame.convertTo(framef, CV_32F);
    blurred.convertTo(blurf, CV_32F);
    Mat result = framef.mul(mask3) + blurf.mul(Scalar(1,1,1) - mask3);
    Mat out;
    result.convertTo(out, CV_8U);
    return out;
}
// fog effect based on depth
Mat fogEffect(Mat &frame, Mat &dmap, double amt) {
    Mat dinv = 255 - dmap;
    Mat dnorm;
    dinv.convertTo(dnorm, CV_32F, 1.0/255.0);
    Mat d3;
    cvtColor(dnorm, d3, COLOR_GRAY2BGR);
    d3 = d3 * amt;
    Mat fog(frame.size(), CV_32FC3, Scalar(200, 200, 210));
    Mat framef;
    frame.convertTo(framef, CV_32F);
    Mat result = framef.mul(Scalar(1,1,1) - d3) + fog.mul(d3);
    Mat out;
    result.convertTo(out, CV_8U);
    return out;
}
int main(int argc, char *argv[]) {
    VideoCapture *cap = new VideoCapture(0);
    if(!cap->isOpened()) {
        cout << "cant open camera" << endl;
        return -1;
    }
    int w = cap->get(CAP_PROP_FRAME_WIDTH);
    int h = cap->get(CAP_PROP_FRAME_HEIGHT);
    double fps = cap->get(CAP_PROP_FPS);
    if(fps <= 0) fps = 30;
    cout << "camera: " << w << "x" << h << endl;
    namedWindow("Video", WINDOW_AUTOSIZE);
    Mat frame, disp;
    Mode mode = COLOR;
    int saveNum = 0, bright = 0, levels = 10, bokehTh = 100;
    double fogAmt = 0.6;
    // recording stuff
    bool rec = false;
    VideoWriter writer;
    string recFile;
    int recFrames = 0;
    // load face cascade
    CascadeClassifier faceCasc;
    bool hasFace = faceCasc.load("../data/haarcascade_frontalface_default.xml");
    if(!hasFace) cout << "warning: no face cascade" << endl;
    // load depth network
    DA2Network *dnet = nullptr;
    try {
        dnet = new DA2Network("../data/model_fp16.onnx");
        cout << "DA2 loaded" << endl;
    } catch(...) {
        cout << "warning: no DA2" << endl;
    }
    cout << "\n--- Controls ---" << endl;
    cout << "c - color, g - grey(opencv), h - grey(custom)" << endl;
    cout << "p - sepia, b - blur(slow), n - blur(fast)" << endl;
    cout << "x - sobel x, y - sobel y, m - magnitude" << endl;
    cout << "l - blur+quantize, f - faces, d - depth" << endl;
    cout << "t - face+depth, e - emboss, i - negative" << endl;
    cout << "+/- brightness" << endl;
    cout << "k - bokeh, o - fog" << endl;
    cout << "r - record video, s - save, q - quit" << endl;
    cout << "----------------\n" << endl;
    while(true) {
        *cap >> frame;
        if(frame.empty()) break;
        auto t1 = chrono::high_resolution_clock::now();
        switch(mode) {
            case COLOR:
                disp = frame.clone();
                break;
            case GREY_CV: {
                Mat g;
                cvtColor(frame, g, COLOR_BGR2GRAY);
                cvtColor(g, disp, COLOR_GRAY2BGR);
                break;
            }
            case GREY_CUSTOM:
                greyscale(frame, disp);
                break; 
            case SEPIA:
                sepia(frame, disp);
                break;
            case BLUR1:
                blur5x5_1(frame, disp);
                break;
            case BLUR2:
                blur5x5_2(frame, disp);
                break;
            case SOBELX: {
                Mat3s sx;
                sobelX3x3(frame, sx);
                convertScaleAbs(sx, disp);
                break;
            }
            case SOBELY: {
                Mat3s sy;
                sobelY3x3(frame, sy);
                convertScaleAbs(sy, disp);
                break;
            }
            case MAG: {
                Mat3s sx, sy;
                sobelX3x3(frame, sx);
                sobelY3x3(frame, sy);
                magnitude(sx, sy, disp);
                break;
            }
            case BLURQUANT:
                blurQuantize(frame, disp, levels);
                break;
            case FACES: {
                disp = frame.clone();
                if(hasFace) {
                    vector<Rect> faces;
                    detectFaces(disp, faces, faceCasc);
                    drawFaces(disp, faces);
                }
                break;
            }
            case DEPTH:
                if(dnet) {
                    try {
                        dnet->set_input(frame, 0.5);
                        Mat dm;
                        dnet->run_network(dm, frame.size());
                        applyColorMap(dm, disp, COLORMAP_MAGMA);
                    } catch(...) {
                        disp = frame.clone();
                        putText(disp, "depth error", Point(10,60), FONT_HERSHEY_SIMPLEX, 0.7, Scalar(0,0,255), 2);
                    }
                } else {
                    disp = frame.clone();
                    putText(disp, "no DA2", Point(10,60), FONT_HERSHEY_SIMPLEX, 0.7, Scalar(0,0,255), 2);
                }
                break;
            case FACE_DEPTH: {
                disp = frame.clone();
                Mat dm;
                bool hasD = false;
                if(dnet) {
                    try {
                        dnet->set_input(frame, 0.5);
                        dnet->run_network(dm, frame.size());
                        hasD = true;
                    } catch(...) {}
                }
                if(hasFace) {
                    vector<Rect> faces;
                    detectFaces(disp, faces, faceCasc);
                    for(int i = 0; i < faces.size(); i++) {
                        string txt = "Face";
                        Scalar col(0,255,0);
                        if(hasD) {
                            double d = avgDepth(dm, faces[i]);
                            char buf[64];
                            sprintf(buf, "%s (%.0f)", depthToStr(d).c_str(), d);
                            txt = buf;
                            if(d > 180) col = Scalar(0,0,255);
                            else if(d > 140) col = Scalar(0,128,255);
                            else if(d > 100) col = Scalar(0,255,255);
                        }
                        rectangle(disp, faces[i], col, 3);
                        int bl;
                        Size ts = getTextSize(txt, FONT_HERSHEY_SIMPLEX, 0.6, 2, &bl);
                        rectangle(disp, Point(faces[i].x, faces[i].y - ts.height - 10),
                                  Point(faces[i].x + ts.width, faces[i].y), col, FILLED);
                        putText(disp, txt, Point(faces[i].x, faces[i].y-5),
                                FONT_HERSHEY_SIMPLEX, 0.6, Scalar(255,255,255), 2);
                    }
                    if(faces.empty()) {
                        putText(disp, "no face", Point(10,80), FONT_HERSHEY_SIMPLEX, 0.7, Scalar(0,0,255), 2);
                    }
                }
                break;
            }
            case EMBOSS:
                emboss(frame, disp);
                break;
            case NEGATIVE:
                negative(frame, disp);
                break;
            case BRIGHT:
                adjustBrightness(frame, disp, bright);
                break;
            case BOKEH:
                if(dnet) {
                    try {
                        dnet->set_input(frame, 0.5);
                        Mat dm;
                        dnet->run_network(dm, frame.size());
                        disp = bokehEffect(frame, dm, bokehTh);
                    } catch(...) {
                        disp = frame.clone();
                        putText(disp, "bokeh error", Point(10,60), FONT_HERSHEY_SIMPLEX, 0.7, Scalar(0,0,255), 2);
                    }
                } else {
                    disp = frame.clone();
                    putText(disp, "need DA2", Point(10,60), FONT_HERSHEY_SIMPLEX, 0.7, Scalar(0,0,255), 2);
                }
                break;
            case FOG:
                if(dnet) {
                    try {
                        dnet->set_input(frame, 0.5);
                        Mat dm;
                        dnet->run_network(dm, frame.size());
                        disp = fogEffect(frame, dm, fogAmt);
                    } catch(...) {
                        disp = frame.clone();
                        putText(disp, "fog error", Point(10,60), FONT_HERSHEY_SIMPLEX, 0.7, Scalar(0,0,255), 2);
                    }
                } else {
                    disp = frame.clone();
                    putText(disp, "need DA2", Point(10,60), FONT_HERSHEY_SIMPLEX, 0.7, Scalar(0,0,255), 2);
                }
                break;
            default:
                disp = frame.clone();
        }
        auto t2 = chrono::high_resolution_clock::now();
        int ms = chrono::duration_cast<chrono::milliseconds>(t2 - t1).count(); 
        putText(disp, "Mode: " + modeName(mode), Point(10,25), FONT_HERSHEY_SIMPLEX, 0.6, Scalar(0,255,0), 2);
        putText(disp, "Processing: " + to_string(ms) + "ms", Point(10,50), FONT_HERSHEY_SIMPLEX, 0.5, Scalar(0,255,0), 1);
        if(mode == BRIGHT)
            putText(disp, "Brightness: " + to_string(bright), Point(10,75), FONT_HERSHEY_SIMPLEX, 0.5, Scalar(0,255,0), 1);
        if(rec) {
            circle(disp, Point(disp.cols-30, 30), 15, Scalar(0,0,255), -1);
            putText(disp, "REC", Point(disp.cols-70, 35), FONT_HERSHEY_SIMPLEX, 0.5, Scalar(0,0,255), 2);
            writer.write(disp);
            recFrames++;
        }
        imshow("Video", disp);
        char key = waitKey(10);
        if(key == 'q') break;
        else if(key == 's') {
            string fn = "capture_" + to_string(saveNum++) + ".png";
            imwrite(fn, disp);
            cout << "saved " << fn << endl;
        }
        else if(key == 'c') mode = COLOR;
        else if(key == 'g') mode = GREY_CV;
        else if(key == 'h') mode = GREY_CUSTOM;
        else if(key == 'p') mode = SEPIA;
        else if(key == 'b') mode = BLUR1;
        else if(key == 'n') mode = BLUR2;
        else if(key == 'x') mode = SOBELX;
        else if(key == 'y') mode = SOBELY;
        else if(key == 'm') mode = MAG;
        else if(key == 'l') mode = BLURQUANT;
        else if(key == 'f') mode = FACES;
        else if(key == 'd') mode = DEPTH;
        else if(key == 't') mode = FACE_DEPTH;
        else if(key == 'e') mode = EMBOSS;
        else if(key == 'i') mode = NEGATIVE;
        else if(key == '+' || key == '=') { mode = BRIGHT; bright = min(bright+10, 100); }
        else if(key == '-') { mode = BRIGHT; bright = max(bright-10, -100); }
        else if(key == 'k') mode = BOKEH;
        else if(key == 'o') mode = FOG;
        else if(key == 'r') {
            if(!rec) {
                time_t now = time(0);
                tm *t = localtime(&now);
                char buf[64];
                strftime(buf, sizeof(buf), "%Y%m%d_%H%M%S", t);
                recFile = "video_" + string(buf) + ".avi";
                writer.open(recFile, VideoWriter::fourcc('M','J','P','G'), fps, Size(w,h), true);
                if(writer.isOpened()) {
                    rec = true;
                    recFrames = 0;
                    cout << "recording: " << recFile << endl;
                }
            } else {
                rec = false;
                writer.release();
                cout << "stopped. " << recFrames << " frames" << endl;
            }
        }
    }
    if(rec) writer.release();
    delete cap;
    if(dnet) delete dnet;
    destroyAllWindows();
    return 0;
}
