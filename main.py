import cv2
import mediapipe as mp
import pyautogui
import math
import time
import numpy as np
import os
import subprocess
import threading
import queue
from mediapipe.tasks import python
from mediapipe.tasks.python import vision

try:
    import screen_brightness_control as sbc
    BRIGHTNESS_AVAILABLE = True
except ImportError:
    BRIGHTNESS_AVAILABLE = False
    print("Warning: screen-brightness-control not available. Brightness control disabled.")

# --- Configuration ---
CAMERA_INDEX = 0
CLICK_THRESHOLD = 0.05
SMOOTHING_FACTOR = 5
FPS_LIMIT = 30
CLICK_COOLDOWN = 0.5
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(SCRIPT_DIR, 'hand_landmarker.task')
FRAME_QUEUE_SIZE = 2  # Small queue to prevent lag

# --- Gesture Modes ---
MODE_MOUSE = "Mouse Control"
MODE_VOLUME = "Volume Control"
MODE_BRIGHTNESS = "Brightness Control"

# --- Global State (Thread-Safe) ---
screen_w, screen_h = pyautogui.size()
state_lock = threading.Lock()

# Shared state
class SharedState:
    def __init__(self):
        self.ploc_x = 0
        self.ploc_y = 0
        self.cloc_x = 0
        self.cloc_y = 0
        self.latest_result = None
        self.last_click_time = 0
        self.current_mode = MODE_MOUSE
        self.current_volume = 50
        self.current_brightness = 50
        self.running = True

shared_state = SharedState()

# --- Helper Functions ---
def get_volume_macos():
    """Get current volume on macOS (0-100)"""
    try:
        result = subprocess.run(['osascript', '-e', 'output volume of (get volume settings)'],
                              capture_output=True, text=True, timeout=1)
        return int(result.stdout.strip())
    except:
        return 50

def set_volume_macos(volume):
    """Set volume on macOS (0-100)"""
    try:
        volume = max(0, min(100, int(volume)))
        subprocess.run(['osascript', '-e', f'set volume output volume {volume}'],
                      capture_output=True, timeout=1)
        return True
    except:
        return False

def get_brightness():
    """Get current brightness (0-100)"""
    if BRIGHTNESS_AVAILABLE:
        try:
            brightness = sbc.get_brightness()
            if isinstance(brightness, list):
                return brightness[0] if brightness else 50
            return brightness
        except:
            return 50
    return 50

def set_brightness(brightness):
    """Set brightness (0-100)"""
    if BRIGHTNESS_AVAILABLE:
        try:
            brightness = max(0, min(100, int(brightness)))
            sbc.set_brightness(brightness)
            return True
        except:
            return False
    return False

def count_extended_fingers(hand_landmarks):
    """Count how many fingers are extended"""
    finger_tips = [4, 8, 12, 16, 20]
    finger_pips = [3, 6, 10, 14, 18]
    
    extended = 0
    for tip, pip in zip(finger_tips, finger_pips):
        if tip == 4:
            if abs(hand_landmarks[tip].x - hand_landmarks[pip].x) > 0.04:
                extended += 1
        else:
            if hand_landmarks[tip].y < hand_landmarks[pip].y - 0.02:
                extended += 1
    
    return extended

def detect_gesture_mode(result):
    """Detect which gesture mode is active"""
    if not result.hand_landmarks:
        return MODE_MOUSE
    
    num_hands = len(result.hand_landmarks)
    
    if num_hands >= 1:
        hand_landmarks = result.hand_landmarks[0]
        handedness = result.handedness[0][0].category_name if result.handedness else "Right"
        
        extended_fingers = count_extended_fingers(hand_landmarks)
        
        index_tip = hand_landmarks[8]
        thumb_tip = hand_landmarks[4]
        pinch_distance = math.hypot(index_tip.x - thumb_tip.x, index_tip.y - thumb_tip.y)
        
        if handedness == "Left" and pinch_distance < 0.15 and extended_fingers == 2:
            return MODE_VOLUME
        
        if extended_fingers >= 4:
            return MODE_BRIGHTNESS
    
    return MODE_MOUSE

def draw_landmarks_on_image(rgb_image, detection_result):
    """Draw hand landmarks on image"""
    hand_landmarks_list = detection_result.hand_landmarks
    annotated_image = np.copy(rgb_image)
    height, width, _ = annotated_image.shape

    connections = [
        (0, 1), (1, 2), (2, 3), (3, 4),
        (0, 5), (5, 6), (6, 7), (7, 8),
        (0, 9), (9, 10), (10, 11), (11, 12),
        (0, 13), (13, 14), (14, 15), (15, 16),
        (0, 17), (17, 18), (18, 19), (19, 20)
    ]
    
    for hand_landmarks in hand_landmarks_list:
        px_landmarks = [(int(lm.x * width), int(lm.y * height)) for lm in hand_landmarks]

        for p1_idx, p2_idx in connections:
            cv2.line(annotated_image, px_landmarks[p1_idx], px_landmarks[p2_idx], (0, 255, 0), 2)

        for x, y in px_landmarks:
            cv2.circle(annotated_image, (x, y), 4, (0, 0, 255), -1)
            
    return annotated_image

def draw_ui_overlay(frame, mode, volume, brightness, fps):
    """Draw UI overlay with mode indicator and values"""
    h, w, _ = frame.shape
    
    overlay = frame.copy()
    cv2.rectangle(overlay, (0, 0), (w, 100), (0, 0, 0), -1)
    cv2.addWeighted(overlay, 0.5, frame, 0.5, 0, frame)
    
    mode_color = (0, 255, 0) if mode == MODE_MOUSE else (255, 165, 0) if mode == MODE_VOLUME else (0, 165, 255)
    cv2.putText(frame, f"Mode: {mode}", (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.9, mode_color, 2)
    
    cv2.putText(frame, f"Volume: {volume}%", (20, 75), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
    cv2.rectangle(frame, (150, 60), (350, 80), (100, 100, 100), 2)
    cv2.rectangle(frame, (150, 60), (150 + int(volume * 2), 80), (0, 255, 0), -1)
    
    if BRIGHTNESS_AVAILABLE:
        cv2.putText(frame, f"Brightness: {brightness}%", (400, 75), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
        cv2.rectangle(frame, (570, 60), (770, 80), (100, 100, 100), 2)
        cv2.rectangle(frame, (570, 60), (570 + int(brightness * 2), 80), (255, 165, 0), -1)
    
    fps_text = f"FPS: {int(fps)}"
    cv2.putText(frame, fps_text, (w - 120, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
    
    return frame

# --- Thread Classes ---
class CameraThread(threading.Thread):
    """Thread for capturing camera frames"""
    def __init__(self, frame_queue):
        super().__init__(daemon=True)
        self.frame_queue = frame_queue
        self.cap = None
        
    def run(self):
        self.cap = cv2.VideoCapture(CAMERA_INDEX)
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
        
        while shared_state.running:
            success, frame = self.cap.read()
            if success:
                frame = cv2.flip(frame, 1)
                # Non-blocking put - drop frame if queue is full
                try:
                    self.frame_queue.put_nowait(frame)
                except queue.Full:
                    # Drop old frame and add new one
                    try:
                        self.frame_queue.get_nowait()
                        self.frame_queue.put_nowait(frame)
                    except:
                        pass
            time.sleep(0.001)
        
        if self.cap:
            self.cap.release()

class DetectionThread(threading.Thread):
    """Thread for hand detection and gesture processing"""
    def __init__(self, frame_queue):
        super().__init__(daemon=True)
        self.frame_queue = frame_queue
        self.landmarker = None
        
    def process_result(self, result: vision.HandLandmarkerResult, output_image: mp.Image, timestamp_ms: int):
        """Callback to process hand landmark results"""
        with state_lock:
            shared_state.latest_result = result
            
            if not result.hand_landmarks:
                return
            
            shared_state.current_mode = detect_gesture_mode(result)
            hand_landmarks = result.hand_landmarks[0]
            
            if shared_state.current_mode == MODE_MOUSE:
                index_tip = hand_landmarks[8]
                thumb_tip = hand_landmarks[4]
                
                target_x = index_tip.x * screen_w
                target_y = index_tip.y * screen_h
                
                shared_state.cloc_x = shared_state.ploc_x + (target_x - shared_state.ploc_x) / SMOOTHING_FACTOR
                shared_state.cloc_y = shared_state.ploc_y + (target_y - shared_state.ploc_y) / SMOOTHING_FACTOR
                
                final_x = min(max(shared_state.cloc_x, 0), screen_w)
                final_y = min(max(shared_state.cloc_y, 0), screen_h)
                
                try:
                    pyautogui.moveTo(final_x, final_y)
                except:
                    pass
                
                shared_state.ploc_x, shared_state.ploc_y = shared_state.cloc_x, shared_state.cloc_y
                
                distance = math.hypot(index_tip.x - thumb_tip.x, index_tip.y - thumb_tip.y)
                current_time = time.time()
                
                if distance < CLICK_THRESHOLD and (current_time - shared_state.last_click_time) > CLICK_COOLDOWN:
                    try:
                        pyautogui.click()
                        shared_state.last_click_time = current_time
                    except:
                        pass
            
            elif shared_state.current_mode == MODE_VOLUME:
                index_tip = hand_landmarks[8]
                thumb_tip = hand_landmarks[4]
                vertical_distance = abs(index_tip.y - thumb_tip.y)
                new_volume = int(vertical_distance * 200)
                new_volume = max(0, min(100, new_volume))
                
                if abs(new_volume - shared_state.current_volume) > 5:
                    shared_state.current_volume = new_volume
                    set_volume_macos(shared_state.current_volume)
            
            elif shared_state.current_mode == MODE_BRIGHTNESS:
                palm_y = sum([hand_landmarks[i].y for i in [0, 5, 9, 13, 17]]) / 5
                new_brightness = int((1.0 - palm_y) * 100)
                new_brightness = max(0, min(100, new_brightness))
                
                if abs(new_brightness - shared_state.current_brightness) > 5:
                    shared_state.current_brightness = new_brightness
                    set_brightness(shared_state.current_brightness)
    
    def run(self):
        BaseOptions = mp.tasks.BaseOptions
        HandLandmarker = mp.tasks.vision.HandLandmarker
        HandLandmarkerOptions = mp.tasks.vision.HandLandmarkerOptions
        VisionRunningMode = mp.tasks.vision.RunningMode

        options = HandLandmarkerOptions(
            base_options=BaseOptions(model_asset_path=MODEL_PATH),
            running_mode=VisionRunningMode.LIVE_STREAM,
            num_hands=2,
            min_hand_detection_confidence=0.5,
            min_hand_presence_confidence=0.5,
            min_tracking_confidence=0.5,
            result_callback=self.process_result
        )

        with HandLandmarker.create_from_options(options) as landmarker:
            self.landmarker = landmarker
            
            while shared_state.running:
                try:
                    frame = self.frame_queue.get(timeout=0.1)
                    rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                    mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_frame)
                    
                    current_timestamp = int(time.time() * 1000)
                    landmarker.detect_async(mp_image, current_timestamp)
                except queue.Empty:
                    continue
                except Exception as e:
                    print(f"Detection error: {e}")

# --- Main ---
def main():
    # Initialize shared state
    shared_state.current_volume = get_volume_macos()
    shared_state.current_brightness = get_brightness()
    
    # Create queues
    frame_queue = queue.Queue(maxsize=FRAME_QUEUE_SIZE)
    
    # Start threads
    camera_thread = CameraThread(frame_queue)
    detection_thread = DetectionThread(frame_queue)
    
    camera_thread.start()
    detection_thread.start()
    
    print("Hand Gesture Control Started (Multithreaded)")
    print("Gestures:")
    print("  - Point with index finger: Mouse control")
    print("  - Pinch (thumb + index): Click")
    print("  - Left hand pinch + vertical movement: Volume control")
    print("  - Open palm + vertical movement: Brightness control")
    print("Press 'q' to quit.")
    
    # FPS tracking
    fps_counter = 0
    fps_start_time = time.time()
    current_fps = 0
    
    # Main UI loop
    while shared_state.running:
        try:
            # Get latest frame for display
            frame = frame_queue.get(timeout=0.1)
            
            # FPS calculation
            fps_counter += 1
            if time.time() - fps_start_time >= 1.0:
                current_fps = fps_counter
                fps_counter = 0
                fps_start_time = time.time()
            
            # Draw visualization
            with state_lock:
                if shared_state.latest_result and shared_state.latest_result.hand_landmarks:
                    frame = draw_landmarks_on_image(frame, shared_state.latest_result)
                    
                    if shared_state.current_mode == MODE_MOUSE:
                        hls = shared_state.latest_result.hand_landmarks[0]
                        idx_tip = hls[8]
                        thb_tip = hls[4]
                        dist = math.hypot(idx_tip.x - thb_tip.x, idx_tip.y - thb_tip.y)
                        if dist < CLICK_THRESHOLD:
                            h, w, _ = frame.shape
                            cx, cy = int(idx_tip.x * w), int(idx_tip.y * h)
                            cv2.circle(frame, (cx, cy), 20, (0, 255, 0), 3)
                
                frame = draw_ui_overlay(frame, shared_state.current_mode, 
                                       shared_state.current_volume, 
                                       shared_state.current_brightness,
                                       current_fps)
            
            cv2.imshow('Hand Gesture Control', frame)
            if cv2.waitKey(1) & 0xFF == ord('q'):
                shared_state.running = False
                break
                
        except queue.Empty:
            continue
        except Exception as e:
            print(f"Main loop error: {e}")
    
    # Cleanup
    shared_state.running = False
    camera_thread.join(timeout=2)
    detection_thread.join(timeout=2)
    cv2.destroyAllWindows()
    print("Application closed.")

if __name__ == "__main__":
    main()
