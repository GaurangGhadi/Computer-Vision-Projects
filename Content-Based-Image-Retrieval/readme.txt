CS 5330 Project 2: Content-Based Image Retrieval
Gaurang Ghadi
Feb 2026 

Video link: [https://drive.google.com/file/d/1XybjvcwEqOiEY5urh5M-ZNY9ilt8YCmO/view?usp=sharing] 
Time travel days used: 2 
CS 5330 - Pattern Recognition and Computer Vision
Northeastern University


Operating System: Linux (Ubuntu)
IDE: VS Code

Build Instructions:
    mkdir build
    cd build
    cmake ..
    make

Running the Executables:

1. Command Line Interface:
    ./cbir <target_image> <database_dir> <method> <num_results>
    
    Methods: baseline, histogram, multihistogram, texture, dnn, custom, banana, bluetrash, face, edge, dominant, composition, dnn_live
    
    Examples:
    ./cbir data/olympus/pic.0535.jpg data/olympus/ histogram 5
    ./cbir data/olympus/pic.0893.jpg data/olympus/ dnn 5
    ./cbir data/olympus/pic.0343.jpg data/olympus/ banana 5

2. GUI Interface:
    ./gui <target_image> <database_dir> <csv_file>
    
    Example:
    ./gui data/olympus/pic.0535.jpg data/olympus/ data/ResNet18_olym.csv
    
    Keyboard Controls:
    - N: Next method
    - P: Previous method
    - Q: Quit

Testing Extensions:

Extension 1 - Blue Trash Can Detection:
    ./cbir data/olympus/pic.0287.jpg data/olympus/ bluetrash 8

Extension 2 - Face-Based Matching:
    ./cbir data/olympus/pic.0226.jpg data/olympus/ face 8

Extension 3 - GUI with Keyboard Controls:
    ./gui data/olympus/pic.0077.jpg data/olympus/ data/ResNet18_olym.csv
    Press N/P to switch methods, Q to quit

Extension 4 - Additional Feature Types:
    ./cbir data/olympus/pic.0535.jpg data/olympus/ edge 8
    ./cbir data/olympus/pic.0535.jpg data/olympus/ dominant 8
    ./cbir data/olympus/pic.0535.jpg data/olympus/ composition 8

Extension 5 - Banana with Spatial Variance:
    ./cbir data/olympus/pic.0343.jpg data/olympus/ banana 8

Extension 6 - Live DNN Embedding:
    ./cbir data/olympus/pic.0893.jpg data/olympus/ dnn_live 8

