import json
import requests

from base64 import b64encode

url = "https://dap.ceda.ac.uk/badc/cru/data/cru_ts/cru_ts_4.08/data/"
username = "zjin007"
password = "sz5CE_gX6BB.3if"
token = b64encode(f"{username}:{password}".encode('utf-8')).decode("ascii")
print(token)
headers = {
    "Authorization": f'Basic {token}',
}
response = requests.request("GET", url, headers=headers)
#print(response.text)