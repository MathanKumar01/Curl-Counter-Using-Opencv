# backend/main.py
# Python FastAPI + OpenCV Backend for Curl Counter

from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
import cv2
import mediapipe as mp
import numpy as np
import json
import base64
from io import BytesIO
from PIL import Image
import math

app = FastAPI()

# Enable CORS
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # In production, specify your frontend URL
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Initialize MediaPipe
mp_pose = mp.solutions.pose
mp_drawing = mp.solutions.drawing_utils
pose = mp_pose.Pose(
    min_detection_confidence=0.5,
    min_tracking_confidence=0.5
)

class ExerciseCounter:
    def __init__(self):
        self.counter = 0
        self.stage = None
        self.form_accuracy = 0
        self.left_stage = None
        self.right_stage = None
        
    def calculate_angle(self, a, b, c):
        """Calculate angle between three points"""
        a = np.array(a)
        b = np.array(b)
        c = np.array(c)
        
        radians = np.arctan2(c[1]-b[1], c[0]-b[0]) - np.arctan2(a[1]-b[1], a[0]-b[0])
        angle = np.abs(radians*180.0/np.pi)
        
        if angle > 180.0:
            angle = 360-angle
            
        return angle
    
    def count_bicep_curls(self, landmarks):
        """Count bicep curls for both arms"""
        try:
            # Get coordinates for LEFT arm
            left_shoulder = [landmarks[mp_pose.PoseLandmark.LEFT_SHOULDER.value].x,
                           landmarks[mp_pose.PoseLandmark.LEFT_SHOULDER.value].y]
            left_elbow = [landmarks[mp_pose.PoseLandmark.LEFT_ELBOW.value].x,
                        landmarks[mp_pose.PoseLandmark.LEFT_ELBOW.value].y]
            left_wrist = [landmarks[mp_pose.PoseLandmark.LEFT_WRIST.value].x,
                        landmarks[mp_pose.PoseLandmark.LEFT_WRIST.value].y]
            
            # Get coordinates for RIGHT arm
            right_shoulder = [landmarks[mp_pose.PoseLandmark.RIGHT_SHOULDER.value].x,
                            landmarks[mp_pose.PoseLandmark.RIGHT_SHOULDER.value].y]
            right_elbow = [landmarks[mp_pose.PoseLandmark.RIGHT_ELBOW.value].x,
                         landmarks[mp_pose.PoseLandmark.RIGHT_ELBOW.value].y]
            right_wrist = [landmarks[mp_pose.PoseLandmark.RIGHT_WRIST.value].x,
                         landmarks[mp_pose.PoseLandmark.RIGHT_WRIST.value].y]
            
            # Calculate angles for both arms
            left_angle = self.calculate_angle(left_shoulder, left_elbow, left_wrist)
            right_angle = self.calculate_angle(right_shoulder, right_elbow, right_wrist)
            
            # Use the arm with more movement (lower angle)
            angle = min(left_angle, right_angle)
            active_arm = "left" if left_angle < right_angle else "right"
            
            # Form accuracy calculation
            if angle > 160:
                form_score = 100
            elif angle < 40:
                form_score = 95
            else:
                form_score = 80
            
            self.form_accuracy = form_score
            
            # Rep counting logic
            feedback = ""
            rep_counted = False
            
            # Down position - arm extended
            if angle > 160:
                if active_arm == "left":
                    self.left_stage = "down"
                else:
                    self.right_stage = "down"
                feedback = "Arm extended - Ready!"
            
            # Up position - arm curled
            if angle < 40:
                if active_arm == "left" and self.left_stage == 'down':
                    self.left_stage = "up"
                    self.counter += 1
                    rep_counted = True
                    feedback = "Great rep! (Left arm)"
                elif active_arm == "right" and self.right_stage == 'down':
                    self.right_stage = "up"
                    self.counter += 1
                    rep_counted = True
                    feedback = "Great rep! (Right arm)"
            
            # Form feedback for middle positions
            if 40 <= angle <= 160:
                if self.left_stage == "down" or self.right_stage == "down":
                    feedback = "Curl up completely"
                else:
                    feedback = "Extend arm fully"
            
            return {
                'count': self.counter,
                'left_angle': round(left_angle, 2),
                'right_angle': round(right_angle, 2),
                'angle': round(angle, 2),
                'active_arm': active_arm,
                'stage': self.left_stage if active_arm == "left" else self.right_stage,
                'accuracy': self.form_accuracy,
                'feedback': feedback,
                'rep_counted': rep_counted
            }
            
        except Exception as e:
            print(f"Error in bicep curl counting: {e}")
            return None
    
    def count_pushups(self, landmarks):
        """Count push-ups"""
        try:
            shoulder = [landmarks[mp_pose.PoseLandmark.LEFT_SHOULDER.value].x,
                       landmarks[mp_pose.PoseLandmark.LEFT_SHOULDER.value].y]
            elbow = [landmarks[mp_pose.PoseLandmark.LEFT_ELBOW.value].x,
                    landmarks[mp_pose.PoseLandmark.LEFT_ELBOW.value].y]
            wrist = [landmarks[mp_pose.PoseLandmark.LEFT_WRIST.value].x,
                    landmarks[mp_pose.PoseLandmark.LEFT_WRIST.value].y]
            
            angle = self.calculate_angle(shoulder, elbow, wrist)
            
            feedback = ""
            if angle > 160:
                self.stage = "up"
                self.form_accuracy = 100
            if angle < 90 and self.stage == 'up':
                self.stage = "down"
                self.counter += 1
                feedback = "Good push-up!"
                self.form_accuracy = 95
                
            if angle < 160 and angle > 90:
                feedback = "Go lower" if self.stage == "up" else "Push up fully"
                self.form_accuracy = 80
            
            return {
                'count': self.counter,
                'angle': round(angle, 2),
                'stage': self.stage,
                'accuracy': self.form_accuracy,
                'feedback': feedback
            }
        except Exception as e:
            print(f"Error in push-up counting: {e}")
            return None
    
    def count_squats(self, landmarks):
        """Count squats"""
        try:
            hip = [landmarks[mp_pose.PoseLandmark.LEFT_HIP.value].x,
                  landmarks[mp_pose.PoseLandmark.LEFT_HIP.value].y]
            knee = [landmarks[mp_pose.PoseLandmark.LEFT_KNEE.value].x,
                   landmarks[mp_pose.PoseLandmark.LEFT_KNEE.value].y]
            ankle = [landmarks[mp_pose.PoseLandmark.LEFT_ANKLE.value].x,
                    landmarks[mp_pose.PoseLandmark.LEFT_ANKLE.value].y]
            
            angle = self.calculate_angle(hip, knee, ankle)
            
            feedback = ""
            if angle > 160:
                self.stage = "up"
                self.form_accuracy = 100
            if angle < 90 and self.stage == 'up':
                self.stage = "down"
                self.counter += 1
                feedback = "Perfect squat!"
                self.form_accuracy = 95
            
            if angle < 160 and angle > 90:
                feedback = "Squat deeper" if self.stage == "up" else "Stand up fully"
                self.form_accuracy = 85
            
            return {
                'count': self.counter,
                'angle': round(angle, 2),
                'stage': self.stage,
                'accuracy': self.form_accuracy,
                'feedback': feedback
            }
        except Exception as e:
            print(f"Error in squat counting: {e}")
            return None
    
    def reset(self):
        """Reset counter"""
        self.counter = 0
        self.stage = None
        self.form_accuracy = 0

# Store active connections
active_connections = {}

@app.get("/")
async def root():
    return {"message": "FitTrack AI Backend Running", "status": "online"}

@app.websocket("/ws")
async def websocket_endpoint(websocket: WebSocket):
    await websocket.accept()
    client_id = id(websocket)
    
    # Initialize counter for this client
    counter = ExerciseCounter()
    exercise_type = "bicep-curls"
    active_connections[client_id] = {
        'websocket': websocket,
        'counter': counter,
        'exercise': exercise_type
    }
    
    print(f"Client {client_id} connected")
    
    try:
        while True:
            # Receive data from client
            data = await websocket.receive()
            
            # Handle text messages (configuration)
            if 'text' in data:
                message = json.loads(data['text'])
                
                if message.get('type') == 'config':
                    exercise_type = message.get('exercise', 'bicep-curls')
                    active_connections[client_id]['exercise'] = exercise_type
                    print(f"Exercise set to: {exercise_type}")
                    
                elif message.get('type') == 'pause':
                    # Handle pause
                    pass
                    
                elif message.get('type') == 'stop':
                    counter.reset()
                    await websocket.send_json({
                        'type': 'stopped',
                        'message': 'Workout stopped'
                    })
            
            # Handle binary data (video frames)
            elif 'bytes' in data:
                try:
                    # Decode image
                    img_bytes = data['bytes']
                    img = Image.open(BytesIO(img_bytes))
                    frame = cv2.cvtColor(np.array(img), cv2.COLOR_RGB2BGR)
                    
                    print(f"Processing frame: {frame.shape}")  # Debug
                    
                    # Process frame with MediaPipe
                    image_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                    image_rgb.flags.writeable = False
                    results = pose.process(image_rgb)
                    image_rgb.flags.writeable = True
                    
                    if results.pose_landmarks:
                        print("Pose detected!")  # Debug
                        landmarks = results.pose_landmarks.landmark
                        
                        # Count reps based on exercise type
                        exercise_data = None
                        if exercise_type == 'bicep-curls':
                            exercise_data = counter.count_bicep_curls(landmarks)
                        elif exercise_type == 'push-ups':
                            exercise_data = counter.count_pushups(landmarks)
                        elif exercise_type == 'squats':
                            exercise_data = counter.count_squats(landmarks)
                        
                        if exercise_data:
                            print(f"Exercise data: {exercise_data}")  # Debug
                            
                            # Send rep count update only when rep is counted
                            if exercise_data.get('rep_counted', False):
                                await websocket.send_json({
                                    'type': 'rep_count',
                                    'count': exercise_data['count']
                                })
                                print(f"Rep counted! Total: {exercise_data['count']}")  # Debug
                            
                            # Send form accuracy
                            await websocket.send_json({
                                'type': 'form_accuracy',
                                'accuracy': exercise_data['accuracy']
                            })
                            
                            # Send feedback if available
                            if exercise_data['feedback']:
                                await websocket.send_json({
                                    'type': 'form_feedback',
                                    'message': exercise_data['feedback']
                                })
                        
                        # Send pose landmarks for drawing
                        landmarks_list = []
                        for landmark in landmarks:
                            landmarks_list.append({
                                'x': landmark.x,
                                'y': landmark.y,
                                'z': landmark.z,
                                'visibility': landmark.visibility
                            })
                        
                        await websocket.send_json({
                            'type': 'pose_data',
                            'landmarks': landmarks_list
                        })
                    else:
                        print("No pose detected in frame")  # Debug
                    
                except Exception as e:
                    print(f"Error processing frame: {e}")
                    import traceback
                    traceback.print_exc()
                    
    except WebSocketDisconnect:
        print(f"Client {client_id} disconnected")
        del active_connections[client_id]
    except Exception as e:
        print(f"WebSocket error: {e}")
        if client_id in active_connections:
            del active_connections[client_id]

if __name__ == "__main__":

    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)