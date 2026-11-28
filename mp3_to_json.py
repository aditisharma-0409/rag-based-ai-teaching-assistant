import whisper
import json
import os

model = whisper.load_model("tiny")  # Much faster on CPU than "base"
audios = os.listdir("audios")

for audio in audios:
    number, title = audio.split("_", 1)
    title = title.replace(".mp3", "")

    out_path = f"jsons/{number}.json"
    if os.path.exists(out_path):
        print(f"Skipping {number} (already done)")
        continue

    print(f"Transcribing {number}: {title}...")
    try:
        result = model.transcribe(f"audios/{audio}", fp16=False)
    except Exception as e:
        print(f"Failed on {audio}: {e}")
        continue

    chunks = [
        {
            "number": int(number),
            "title": title,
            "start": seg["start"],
            "end": seg["end"],
            "text": seg["text"]
        }
        for seg in result["segments"]
    ]

    with open(out_path, "w", encoding="utf-8") as f:
        json.dump({"chunks": chunks, "text": result["text"]}, f, indent=4)