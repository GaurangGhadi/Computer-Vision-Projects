/*
 * calibar_gl.cpp (OpenGL)  
 * CS 5330 Project 4 
 * Gaurang Ghadi 
 * March 2026 
 */ 
#include <iostream>
#include <vector>
#include <cmath>
#include <opencv2/opencv.hpp>
#include <GL/gl.h>
#include <GL/glu.h>
#include <GL/freeglut.h>
using namespace std;
using namespace cv;
const int BW=9, BH=6;
VideoCapture cap;
Mat camMat;
vector<double> distC;
bool calibrated = false;
GLuint bgTex;
int wW=640, wH=480;
vector<Vec3f> makeWorldPts() {
    vector<Vec3f> pts;
    for(int r=0;r<BH;r++) for(int c=0;c<BW;c++) pts.push_back(Vec3f(c,-r,0));
    return pts;
}
// opencv camera matrix 
void buildProj(Mat &cm, int w, int h, float np, float fp, double *m) {
    double fx=cm.at<double>(0,0), fy=cm.at<double>(1,1);
    double cx=cm.at<double>(0,2), cy=cm.at<double>(1,2);
    m[0]=2*fx/w; m[1]=0; m[2]=0; m[3]=0;
    m[4]=0; m[5]=2*fy/h; m[6]=0; m[7]=0;
    m[8]=1-2*cx/w; m[9]=2*cy/h-1; m[10]=-(fp+np)/(fp-np); m[11]=-1;
    m[12]=0; m[13]=0; m[14]=-2*fp*np/(fp-np); m[15]=0;
}
// opengl modelview 
void buildMV(Mat &rv, Mat &tv, double *m) {
    Mat R; Rodrigues(rv, R);
    m[0]=R.at<double>(0,0);  m[1]=-R.at<double>(1,0);  m[2]=-R.at<double>(2,0);  m[3]=0;
    m[4]=R.at<double>(0,1);  m[5]=-R.at<double>(1,1);  m[6]=-R.at<double>(2,1);  m[7]=0;
    m[8]=R.at<double>(0,2);  m[9]=-R.at<double>(1,2);  m[10]=-R.at<double>(2,2); m[11]=0;
    m[12]=tv.at<double>(0);  m[13]=-tv.at<double>(1);   m[14]=-tv.at<double>(2);  m[15]=1;
}
void drawBG(Mat &frame) {
    Mat fl; flip(frame, fl, 0);
    glDisable(GL_DEPTH_TEST); glDisable(GL_LIGHTING);
    glMatrixMode(GL_PROJECTION); glPushMatrix(); glLoadIdentity(); gluOrtho2D(0,wW,0,wH);
    glMatrixMode(GL_MODELVIEW); glPushMatrix(); glLoadIdentity();
    glEnable(GL_TEXTURE_2D);
    glBindTexture(GL_TEXTURE_2D, bgTex);
    glTexImage2D(GL_TEXTURE_2D, 0, GL_RGB, fl.cols, fl.rows, 0, GL_BGR_EXT, GL_UNSIGNED_BYTE, fl.data);
    glBegin(GL_QUADS);
    glTexCoord2f(0,0); glVertex2f(0,0);
    glTexCoord2f(1,0); glVertex2f(wW,0);
    glTexCoord2f(1,1); glVertex2f(wW,wH);
    glTexCoord2f(0,1); glVertex2f(0,wH);
    glEnd();
    glDisable(GL_TEXTURE_2D);
    glMatrixMode(GL_PROJECTION); glPopMatrix();
    glMatrixMode(GL_MODELVIEW); glPopMatrix();
}
void setMat(float r, float g, float b) {
    float a[]={r*.3f,g*.3f,b*.3f,1}, d[]={r,g,b,1}, s[]={.2f,.2f,.2f,1};
    glMaterialfv(GL_FRONT_AND_BACK, GL_AMBIENT, a);
    glMaterialfv(GL_FRONT_AND_BACK, GL_DIFFUSE, d);
    glMaterialfv(GL_FRONT_AND_BACK, GL_SPECULAR, s);
    glMaterialf(GL_FRONT_AND_BACK, GL_SHININESS, 30);
}
void quad(float x1,float y1,float z1, float x2,float y2,float z2,
          float x3,float y3,float z3, float x4,float y4,float z4) {
    float ux=x2-x1,uy=y2-y1,uz=z2-z1, vx=x4-x1,vy=y4-y1,vz=z4-z1;
    float nx=uy*vz-uz*vy, ny=uz*vx-ux*vz, nz=ux*vy-uy*vx;
    float l=sqrt(nx*nx+ny*ny+nz*nz);
    if(l>0){nx/=l;ny/=l;nz/=l;}
    glNormal3f(nx,ny,nz);
    glBegin(GL_QUADS);
    glVertex3f(x1,y1,z1); glVertex3f(x2,y2,z2); glVertex3f(x3,y3,z3); glVertex3f(x4,y4,z4);
    glEnd();
}
void tri(float x1,float y1,float z1, float x2,float y2,float z2, float x3,float y3,float z3) {
    float ux=x2-x1,uy=y2-y1,uz=z2-z1, vx=x3-x1,vy=y3-y1,vz=z3-z1;
    float nx=uy*vz-uz*vy, ny=uz*vx-ux*vz, nz=ux*vy-uy*vx;
    float l=sqrt(nx*nx+ny*ny+nz*nz);
    if(l>0){nx/=l;ny/=l;nz/=l;}
    glNormal3f(nx,ny,nz);
    glBegin(GL_TRIANGLES);
    glVertex3f(x1,y1,z1); glVertex3f(x2,y2,z2); glVertex3f(x3,y3,z3);
    glEnd();
}
void drawShadedHouse() {
    float x1=1,y1=-1,x2=7,y2=-4,bz=0,rz=3,pz=5,mx=4;
    // ground
    setMat(.2,.6,.2);
    quad(-1,1,-.01, BW,1,-.01, BW,-BH,-.01, -1,-BH,-.01);
    // walls
    setMat(.85,.75,.55);
    // front 
    quad(x1,y1,bz, x2,y1,bz, x2,y1,rz, x1,y1,rz); 
    // back 
    quad(x2,y2,bz, x1,y2,bz, x1,y2,rz, x2,y2,rz); 
    // left 
    quad(x1,y2,bz, x1,y1,bz, x1,y1,rz, x1,y2,rz); 
    // right 
    quad(x2,y1,bz, x2,y2,bz, x2,y2,rz, x2,y1,rz); 
    tri(x1,y1,rz, x2,y1,rz, mx,y1,pz); 
    tri(x2,y2,rz, x1,y2,rz, mx,y2,pz); 
    // roof
    setMat(.6,.15,.1);
    quad(x1,y1,rz, mx,y1,pz, mx,y2,pz, x1,y2,rz);
    quad(mx,y1,pz, x2,y1,rz, x2,y2,rz, mx,y2,pz);
    // door
    setMat(.4,.25,.1);
    quad(3.5,y1+.01,bz, 4.5,y1+.01,bz, 4.5,y1+.01,1.8, 3.5,y1+.01,1.8);
    // windows
    setMat(.6,.8,.95);
    quad(2,y1+.01,1.5, 3,y1+.01,1.5, 3,y1+.01,2.5, 2,y1+.01,2.5);
    quad(5,y1+.01,1.5, 6,y1+.01,1.5, 6,y1+.01,2.5, 5,y1+.01,2.5);
    // chimney
    setMat(.4,.35,.35);
    float cl=5.5,cr=6.3,cf=y2+.5,cb=y2+1.3,ct=pz-.3;
    quad(cl,cf,rz,cr,cf,rz,cr,cf,ct,cl,cf,ct);
    quad(cr,cf,rz,cr,cb,rz,cr,cb,ct,cr,cf,ct);
    quad(cr,cb,rz,cl,cb,rz,cl,cb,ct,cr,cb,ct);
    quad(cl,cb,rz,cl,cf,rz,cl,cf,ct,cl,cb,ct);
    quad(cl,cf,ct,cr,cf,ct,cr,cb,ct,cl,cb,ct);
}
void display() {
    glClear(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT);
    Mat frame; cap >> frame;
    if(frame.empty()) return;
    Mat gray; cvtColor(frame, gray, COLOR_BGR2GRAY);
    vector<Point2f> corners;
    bool found = findChessboardCorners(frame, Size(BW,BH), corners,
                    CALIB_CB_ADAPTIVE_THRESH|CALIB_CB_FAST_CHECK|CALIB_CB_NORMALIZE_IMAGE);
    if(found) cornerSubPix(gray, corners, Size(11,11), Size(-1,-1),
                           TermCriteria(TermCriteria::EPS+TermCriteria::COUNT, 30, 0.001)); 
    drawBG(frame);
    if(calibrated && found) {
        Mat rv, tv;
        solvePnP(makeWorldPts(), corners, camMat, distC, rv, tv);
        double pm[16]; buildProj(camMat, wW, wH, 0.1, 1000, pm);
        glMatrixMode(GL_PROJECTION); glLoadMatrixd(pm);
        double mv[16]; buildMV(rv, tv, mv);
        glMatrixMode(GL_MODELVIEW); glLoadMatrixd(mv);
        glEnable(GL_DEPTH_TEST); glEnable(GL_LIGHTING);
        glEnable(GL_LIGHT0); glEnable(GL_NORMALIZE);
        float lp[]={4,-2,10,1}, la[]={.3,.3,.3,1}, ld[]={.8,.8,.8,1};
        glLightfv(GL_LIGHT0, GL_POSITION, lp);
        glLightfv(GL_LIGHT0, GL_AMBIENT, la);
        glLightfv(GL_LIGHT0, GL_DIFFUSE, ld);
        glClear(GL_DEPTH_BUFFER_BIT);
        drawShadedHouse();
        glDisable(GL_LIGHTING); glDisable(GL_DEPTH_TEST);
    }
    glutSwapBuffers();
}
void idle() { glutPostRedisplay(); }
void keyboard(unsigned char k, int, int) {
    if(k=='q'||k==27) { cap.release(); exit(0); }
    if(k=='l') {
        FileStorage fs("calibration.yml", FileStorage::READ);
        if(fs.isOpened()) { fs["camera_matrix"]>>camMat; fs["distortion_coefficients"]>>distC; calibrated=true; cout<<"Loaded!\n"; }
        else cout << "Can't open calibration.yml\n";
    }
}
void reshape(int w, int h) { wW=w; wH=h; glViewport(0,0,w,h); }
int main(int argc, char *argv[]) {
    cap.open(0);
    if(!cap.isOpened()) { cerr << "Can't open camera\n"; return -1; }
    Mat tf; cap >> tf;
    if(!tf.empty()) { wW=tf.cols; wH=tf.rows; } 
    string cf = argc>1 ? argv[1] : "calibration.yml";
    FileStorage fs(cf, FileStorage::READ);
    if(fs.isOpened()) {
        fs["camera_matrix"]>>camMat; fs["distortion_coefficients"]>>distC;
        calibrated=true; cout << "Loaded calibration\n";
    } else cout << "No cal file. Press 'l' to load.\n";
    glutInit(&argc, argv);
    glutInitDisplayMode(GLUT_DOUBLE|GLUT_RGB|GLUT_DEPTH);
    glutInitWindowSize(wW, wH);
    glutCreateWindow("OpenGL AR - Shaded House");
    glGenTextures(1, &bgTex);
    glBindTexture(GL_TEXTURE_2D, bgTex);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_LINEAR);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_LINEAR);
    glClearColor(0,0,0,1);
    glutDisplayFunc(display); glutIdleFunc(idle);
    glutKeyboardFunc(keyboard); glutReshapeFunc(reshape);
    cout << "l=load calibration, q=quit\n";
    glutMainLoop();
    return 0;
}
