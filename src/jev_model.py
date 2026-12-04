import ollama
from abc import ABC, abstractmethod 

class BaseJev(ABC):
    
    @abstractmethod
    def install():
        ...
        
    @abstractmethod
    def ask():
        ...
        

class FridaQwenJev(BaseJev):
    ...
    

class OllamaJev(BaseJev):
    
    def install(self, model: str):
        self.model = model
        return self
        
    def ask(self, query: dict):
        state = query['state']
        questions = query['questions']
        response = ollama.systemone(self.model, state, questions)
        return response['answers']


