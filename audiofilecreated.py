from gtts import gTTS
import os

os.makedirs("audio", exist_ok=True)

commands = {
    "left.mp3": "Turn left",
    "right.mp3": "Turn right",
    "forward.mp3": "Move forward",
    "slow.mp3": "Slow down",
    "stop.mp3": "Stop",
    "avoid_left.mp3": "Avoid left",
    "avoid_right.mp3": "Avoid right"
}

for file, text in commands.items():
    tts = gTTS(text=text, lang='en')
    tts.save("audio/" + file)

print("MP3 audio files created")