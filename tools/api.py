import requests
from typing import List, Dict
from pydantic.v1 import BaseModel
from langchain.tools import Tool
import pandas as pd

BASE_URL = "https://jsonplaceholder.typicode.com/"

def get_list_api():
    return f'''

    you can get access to API BASE_URL and have 6 commoin resource:
    {BASE_URL}/posts: for getting all posts
    {BASE_URL}/posts/id: the id for getting specific posts given id

    {BASE_URL}/comments: for getting all comments
    {BASE_URL}/comments/id: the id for getting specific posts comments id

    {BASE_URL}/users: for getting all users
    {BASE_URL}/users/id: the id for getting specific posts users id

'''
class RunGetDataApi(BaseModel):
    URL: str

def run_get_data_api(URL):
    try:
        response = requests.get(URL)
        response.raise_for_status()  # Raises
        
        #HTTPError for bad responses
        return response.json()
    except requests.exceptions.RequestException as e:
        print(f"Kesalahan mengambil postingan: {e}")
        return []
    
run_get_data_api_tool = Tool.from_function(
    name="run_get_data_api",
    description="Run a get data api.",
    func=run_get_data_api,
    args_schema=RunGetDataApi
)

