import os
import subprocess

files =os.listdir('videos')

for file in files:
    tutorial_number, file_name = file.split("_", 1)
    
    # remove .mp4
    file_name = file_name.replace(".mp4", "")
    
    # take only topic after "："
    if "：" in file_name:
        file_name = file_name.split("：", 1)[1]
    
    print(int(tutorial_number), file_name.strip())
    subprocess.run(["ffmpeg", "-i",f"videos/{file}", f"audios/{tutorial_number}_{file_name}.mp3"])