from transformers import pipeline
import gc
from src.jev_model import BaseJev
import torch
from subprocess import run

class Frida(BaseJev):
    
    def __init__(self, name = None):
        self.model = 'Frida-v2' if not name else name
        
    def install(self, path: str = "ai-forever/FRIDA-Decisions-V2-1.8B", device=0):
        self.__model = pipeline("decision", model=path,
                  trust_remote_code=True, dtype="auto", device=device)
        return self
    
    def ask(self, query: dict):
        response = self.__model(query)
        return response
    
    def __del__(self):
        gc.collect()
        torch.cuda.empty_cache()