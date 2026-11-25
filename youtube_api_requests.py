import requests
import os
from dotenv import load_dotenv

load_dotenv()

API_KEY = os.getenv("youtube_data_api") 


url = "https://www.googleapis.com/youtube/v3/search"

params = {
    "part": "snippet",
    "q": "smartphone review",
    "type": "video",
    "maxResults": 10,
    "key": API_KEY
}

response = requests.get(url, params=params)

print(response.json())