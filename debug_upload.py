import requests
import os

# Create a dummy image
from PIL import Image
img = Image.new('RGB', (100, 100), color = 'red')
img.save('debug_test_image.jpg')

url = 'http://localhost:5000/api/upload'
files = {'file': open('debug_test_image.jpg', 'rb')}

try:
    print(f"Sending POST request to {url}...")
    response = requests.post(url, files=files)
    print(f"Status Code: {response.status_code}")
    print(f"Response Body: {response.text}")
except Exception as e:
    print(f"Connection Error: {e}")
