import cv2
import numpy as np
import pandas as pd
import openpose as op
from pathlib import Path
from ultralytics import YOLO
from torch.utils.data import Dataset
from sklearn.preprocessing import LabelEncoder

class VolleyballFeatureExtractor:
    def __init__(self, yolo_weights='yolov8n.pt', window_size=5):
        self.ball_model = YOLO(yolo_weights)
        self.window_size = window_size
        params = {
            "model_folder": "models/",
            "net_resolution": "368x368",
            "model_pose": "COCO"
        }
        self.opWrapper = op.WrapperPython()
        self.opWrapper.configure(params)
        self.opWrapper.start()

    def extract_features(self, video_path):
        # Using YOLOv8 to detect balls and OpenPose to detect skeletal points
        cap = cv2.VideoCapture(video_path)
        ball_positions = []
        player_positions = []
        
        while cap.isOpened():
            ret, frame = cap.read()
            if not ret: break
            
            # YOLO detects ball position
            ball_results = self.ball_model(frame)
            ball_pos = self._get_ball_position(ball_results)
            ball_positions.append(ball_pos)
            
            # OpenPose detects bone points 
            player_pos = self._get_player_position(frame)  
            player_positions.append(player_pos)
        
        # Calculate four types of features
        features = {
            'ball_speed': self._calc_ball_velocity(ball_positions),
            'player_speed': self._calc_player_velocity(player_positions),
            'target_distance': self._calc_target_distance(ball_positions, player_positions),
            'player_distance': self._calc_player_distance(player_positions)
        }
        return features

    def _calc_ball_velocity(self, positions):
        """Calculate ball velocity (BV) using the average velocity of the first 5 frames."""
        velocities = []
        for i in range(self.window_size, len(positions)):
            dx = positions[i][0] - positions[i-self.window_size][0]
            dy = positions[i][1] - positions[i-self.window_size][1]
            velocity = np.sqrt(dx**2 + dy**2) / (self.window_size / 30)  
            
            if len(velocities) >= 5:
                current_avg = np.mean(velocities[-5:])
                velocities.append(current_avg)
            else:
                velocities.append(velocity)
        
        return np.array(velocities)  

    def _calc_target_distance(self, ball_positions, player_positions):
        """Calculate target distance (TD) using polynomial fitting and linear extrapolation."""
        if len(ball_positions) < 2 or len(player_positions) < 1:
            return 0.0
        
        # Method 1: Polynomial fitting (requires at least 5 frames of data)
        if len(ball_positions) >= 5:
            try:
                recent_balls = ball_positions[-5:]
                x = np.array([p[0] for p in recent_balls])
                y = np.array([p[1] for p in recent_balls])
                t = np.arange(5)
                
                # Use weighted least squares, with higher weights for recent frames
                weights = np.linspace(0.5, 1, 5)
                poly_x = np.poly1d(np.polyfit(t, x, 2, w=weights))
                poly_y = np.poly1d(np.polyfit(t, y, 2, w=weights))
                predicted_pos = (float(poly_x(5)), float(poly_y(5)))
                
                # Check if the predicted position is valid
                if not self._is_valid_position(predicted_pos):
                    raise ValueError("Invalid predicted position")
                    
                use_poly_fit = True
            except:
                use_poly_fit = False
        else:
            use_poly_fit = False
        
        # Method 2: Linear extrapolation (alternative method)
        if not use_poly_fit:
            contact_pos = ball_positions[-2]
            current_pos = ball_positions[-1]
            dx = current_pos[0] - contact_pos[0]
            dy = current_pos[1] - contact_pos[1]
            predicted_pos = (
                current_pos[0] + dx * 1.5,
                current_pos[1] + dy * 1.5
            )
        
        l_hip = player_positions[-1][7]  # K8
        r_hip = player_positions[-1][8]  # K9
        player_pos = (
            (l_hip[0] + r_hip[0]) / 2,
            (l_hip[1] + r_hip[1]) / 2
        ) 

        distance = np.sqrt(
            (predicted_pos[0] - player_pos[0])**2 + 
            (predicted_pos[1] - player_pos[1])**2
        )
        return distance

    def _is_valid_position(self, pos):
        """Check if the predicted position is within a reasonable range."""
        x, y = pos
        return 0 <= x < 1920 and 0 <= y < 1080 

    def _calc_target_distance(self, ball_positions, player_positions):
        """Use polynomial fitting to predict the landing point of the ball and calculate the target distance (TD)."""
        if len(ball_positions) < 5 or len(player_positions) < 1:  
            return 0.0
        
        recent_balls = ball_positions[-5:]
        x = np.array([p[0] for p in recent_balls])
        y = np.array([p[1] for p in recent_balls])
        t = np.arange(5)  
        
        try:
            # Quadratic polynomial fitting of x and y coordinates
            poly_x = np.poly1d(np.polyfit(t, x, 2))
            poly_y = np.poly1d(np.polyfit(t, y, 2))
            
            # predict the landing point of the ball at t=5
            predicted_pos = (float(poly_x(5)), float(poly_y(5)))
        except:
            # If the fitting fails, use linear extrapolation as a backup method
            dx = ball_positions[-1][0] - ball_positions[-2][0]
            dy = ball_positions[-1][1] - ball_positions[-2][1]
            predicted_pos = (
                ball_positions[-1][0] + dx * 1.5,
                ball_positions[-1][1] + dy * 1.5
            )
        
        l_hip = player_positions[-1][7]  # (K8)
        r_hip = player_positions[-1][8]  # (K9)
        player_pos = (
            (l_hip[0] + r_hip[0]) / 2,
            (l_hip[1] + r_hip[1]) / 2
        )
        
        # Calculate distance between predicted drop position and player position
        distance = np.sqrt(
            (predicted_pos[0] - player_pos[0])**2 + 
            (predicted_pos[1] - player_pos[1])**2
        )
        return distance

    def _get_player_position(self, frame):
        """Obtain 13 key points of the player"""
        params = {
            "model_folder": "models/",
            "net_resolution": "368x368",
            "model_pose": "COCO"  # 18 key points for using the COCO model (including the 13 we need)
        }
   
        opWrapper = op.WrapperPython()
        opWrapper.configure(params)
        opWrapper.start()
        
        datum = op.Datum()
        datum.cvInputData = frame
        opWrapper.emplaceAndPop([datum])
        
        if datum.poseKeypoints is not None:
            keypoint_indices = {
                'head': 0,         # K1
                'l_shoulder': 5,  # K2
                'r_shoulder': 2,   # K3
                'l_elbow': 6,      # K4
                'r_elbow': 3,      # K5
                'l_wrist': 7,      # K6
                'r_wrist': 4,      # K7
                'l_hip': 11,       # K8
                'r_hip': 8,        # K9
                'l_knee': 12,      # K10
                'r_knee': 9,       # K11
                'l_ankle': 13,     # K12
                'r_ankle': 10      # K13
            }
            keypoints = datum.poseKeypoints[0]
            return [(float(keypoints[idx][0]), float(keypoints[idx][1])) 
                    for idx in keypoint_indices.values()]
        
        return [(0.0, 0.0)] * 13

    def _calc_player_velocity(self, positions):
        """Obtain PV"""
        velocities = []
        for i in range(self.window_size, len(positions)):
            l_hip = positions[i][7]  # K8 (left hip)
            r_hip = positions[i][8]   # K9 (right hip)
            curr_pos = ((l_hip[0]+r_hip[0])/2, (l_hip[1]+r_hip[1])/2)
            
            l_hip_prev = positions[i-self.window_size][7]
            r_hip_prev = positions[i-self.window_size][8]
            prev_pos = ((l_hip_prev[0]+r_hip_prev[0])/2, (l_hip_prev[1]+r_hip_prev[1])/2)
            
            dx = curr_pos[0] - prev_pos[0]
            dy = curr_pos[1] - prev_pos[1]
            velocity = np.sqrt(dx**2 + dy**2) / (self.window_size / 30)  
            velocities.append(velocity)
        return np.mean(velocities) if velocities else 0.0

    def _calc_player_distance(self, positions):
        """Calculating PD based on the midpoint of the ankle"""
        if len(positions) < 2:
            return 0.0
        
        # Starting frame ankle midpoint (K12 and K13)
        l_ankle_start = positions[0][11]  # K12 (left ankle)
        r_ankle_start = positions[0][12]  # K13 (right ankle)
        start_pos = ((l_ankle_start[0]+r_ankle_start[0])/2, 
                     (l_ankle_start[1]+r_ankle_start[1])/2)
        
        # Ending frame ankle midpoint (K12 and K13)
        l_ankle_end = positions[-1][11]
        r_ankle_end = positions[-1][12]
        end_pos = ((l_ankle_end[0]+r_ankle_end[0])/2,
                   (l_ankle_end[1]+r_ankle_end[1])/2)
        
        return np.sqrt((end_pos[0]-start_pos[0])**2 + (end_pos[1]-start_pos[1])**2)
    

class FeatureDataset(Dataset):
    def __init__(self, dataset_dir, output_dir='output_features'):
        self.extractor = VolleyballFeatureExtractor()
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(exist_ok=True)

        csv_files = list(Path(dataset_dir).glob('*.csv'))

        for csv_file in csv_files:
            labels = pd.read_csv(csv_file)
            
            video_path = csv_file.with_suffix('.mp4')
            if not video_path.exists():
                print(f'Warning: Could not find the corresponding video file {video_path}')
                continue

            features = self.extractor.extract_features(video_path)
            
            le_action = LabelEncoder()
            labels['action_encoded'] = le_action.fit_transform(labels['name'])
            
            self._save_features_to_csv(
                features=[features],  
                labels=labels,
                output_path=self.output_dir / f"{csv_file.stem}_features.csv"
            )

    def _save_features_to_csv(self, output_path):
        """Save extracted features to a CSV file"""
        features_df = pd.DataFrame({
            'BV': [f['ball_velocity'] for f in self.features],
            'PV': [f['player_velocity'] for f in self.features],
            'TD': [f['targeted_distance'] for f in self.features],
            'PD': [f['player_distance'] for f in self.features]
        })

        result_df = pd.concat([labels, features_df], axis=1)
        
        result_df.to_csv(output_path, index=False)
        print(f"Features saved to {output_path}")

    def __len__(self):
        return len(self.features)

    def __getitem__(self, idx):
        return {
            'features': np.array([
                self.features[idx]['ball_speed'],
                self.features[idx]['player_speed'],
                self.features[idx]['target_distance'],
                self.features[idx]['player_distance']
            ], dtype=np.float32),
            'label': self.labels.iloc[idx]['action_encoded']
        }