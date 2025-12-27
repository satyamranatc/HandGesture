# Hand Gesture Control ✋🖱️

Control your Mac without touching the mouse or keyboard! This generic AI project lets you use simple hand gestures to move the cursor, click, and even adjust volume and brightness.

## How to Set It Up 🛠️

1. **Make sure you have Python installed.**
2. **Open your terminal** (Command + Space, type "Terminal").
3. **Navigate to this folder:**
   ```bash
   cd "/Users/satyamrana/Desktop/Ai Projects/HandGesture"
   ```
4. **Install the required libraries** (copy and paste this):
   ```bash
   pip install -r requirements.txt
   ```

## How to Run It 🏃‍♂️

Just run this command in your terminal:

```bash
python main.py
```

A camera window will pop up, and you're ready to go!

## Gesture Guide 🎓

The app automatically detects what you are trying to do based on your hand shape.

### 🖱️ Mouse Control (Right or Left Hand)

- **Move Cursor:** simple point with your **Index Finger**. The mouse follows your finger tip.
- **Click:** Pinch your **Thumb** and **Index Finger** together. You'll see a green circle when it clicks.

### 🔊 Volume Control (Left Hand)

- **Activate:** Use your **Left Hand** and verify the screen says "Mode: Volume Control".
- **Gesture:** Make a **Pinch** shape (like holding a coin).
- **Action:** Move your hand **Up** to increase volume, **Down** to decrease.

### ☀️ Brightness Control (Either Hand)

- **Activate:** Open your hand fully (show **5 Fingers**).
- **Gesture:** Keep your palm open.
- **Action:** Move your hand **Up** to make the screen brighter, **Down** to dim it.

## Tips 💡

- Ideally, stand or sit so the camera can see your hands clearly.
- If the mouse feels jittery, try moving a bit slower; the app tries to smooth out shaky movements.
- **To Quit:** Click on the camera window and press the **'q'** key on your keyboard.

Enjoy your magic hands! ✨
