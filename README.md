# Re-Identification in a Single Feed

This model uses YOLOv11 for object detection, and DeepSORT for object tracking in conjunction with torchreid embedder for re-identification

### Setup
1. Setup a virtual environment in visual studio code
2. Select python interpreter with python version: 3.11.5
3. Activate venv using command 
            .venv\Scripts\activate
4. Install dependencies using command
            python -m pip install -r requirements.txt
5. After successful installation of all requirements put the path of your pre-trained model in the file detection_and_tracking.py (line 7)
7. Run the code using command
            python detection_and_tracking.py

### Outputs

![Image 1](<Screenshot 2025-06-30 041015.png>)


![Image 2](<Screenshot 2025-06-30 041146.png>)


![Image 3](<Screenshot 2025-06-30 041429.png>)