import os
from langchain_huggingface import ChatHuggingFace, HuggingFaceEndpoint
from langchain.schema import HumanMessage
from dotenv import load_dotenv

load_dotenv()

HUGGINGFACE_ACCESS_KEY = os.getenv("HUGGINGFACE_ACCESS_KEY")

llm = HuggingFaceEndpoint(
    repo_id="meta-llama/Meta-Llama-3-8B-Instruct",
    task= "text-generation"
)

model = ChatHuggingFace(llm=llm)



class WaterIntakeAgent:
    def __init__(self):
        self.history =[]
    
    def analyze_intake(self,intake_ml):

        prompt = f"""
           You are a hydration assistant. The user has consumed  {intake_ml} ml of water today.
           provide a hydration status and suggest if they need to drink more water
           """
        response = model.invoke([HumanMessage(content=prompt)])

        return response.content
    
if __name__ == "__main__":
    agent = WaterIntakeAgent()
    intake = 1500
    feedback = agent.analyze_intake(intake)
    print(f"Hydration Analysis:{feedback}")


