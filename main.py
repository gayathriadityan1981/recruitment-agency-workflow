# %%

from langchain_google_genai import ChatGoogleGenerativeAI


# %%
import os
import json
from dotenv import load_dotenv
from langchain_openai import ChatOpenAI
# ==========================================
# 1️⃣ Setup & Model Loading
# ==========================================
load_dotenv()

with open("config.json", "r") as f:
    config = json.load(f)

provider = config["provider"]
model_cfg = config[provider]

if provider == "openai":
    llm = ChatOpenAI(
        model=model_cfg.get("model"),
        temperature=model_cfg.get("temperature", 0.5),
        max_tokens=model_cfg.get("max_tokens", 200),
        api_key=os.getenv("OPENAI_KEY"),
    )
elif provider == "gemini":
    llm = ChatGoogleGenerativeAI(
        model=model_cfg.get("model"),
        temperature=model_cfg.get("temperature", 0.5),
        max_output_tokens=model_cfg.get("max_output_tokens", 200),
        google_api_key=os.getenv("GOOGLE_API_KEY"),
    )
else:
    raise ValueError("Invalid provider in config.json — must be 'openai' or 'gemini'.")


# %%
from typing_extensions import TypedDict
class State(TypedDict):
    application : str
    experience_level :str
    skill_match :str
    response :str
    

# %%
from langgraph.graph import StateGraph
workflow = StateGraph(State)


# %%
from langchain_core.prompts import ChatPromptTemplate
def categorize_experience(state: State) -> State:
  print("\nCategorizing the experience level of candidate : ")
  prompt = ChatPromptTemplate.from_template(
      "Based on the following job application, categorize the candidate as 'Entry-level', 'Mid-level' or 'Senior-level'"
      "Application : {application}"
  )
  chain = prompt | llm
  experience_level = chain.invoke({"application": state["application"]}).content
  print(f"Experience Level : {experience_level}")
  return {"experience_level" : experience_level}

def assess_skillset(state: State) -> State:
  print("\nAssessing the skillset of candidate : ")
  prompt = ChatPromptTemplate.from_template(
      "Based on the job application for a Python Developer, assess the candidate's skillset"
      "Respond with either 'Match' or 'No Match'"
      "Application : {application}"
  )
  chain = prompt | llm
  skill_match = chain.invoke({"application": state["application"]}).content
  print(f"Skill Match : {skill_match}")
  return {"skill_match" : skill_match}

def schedule_hr_interview(state: State) -> State:
  print("\nScheduling the interview : ")
  return {"response" : "Candidate has been shortlisted for an HR interview."}

def escalate_to_recruiter(state: State) -> State:
  print("Escalating to recruiter")
  return {"response" : "Candidate has senior-level experience but doesn't match job skills."}

def reject_application(state: State) -> State:
  print("Sending rejecting email")
  return {"response" : "Candidate doesn't meet JD and has been rejected."}

# %%
from langgraph.graph import START, END ,StateGraph
workflow = StateGraph(State)
workflow.add_node("categorize_experience",categorize_experience)
workflow.add_node("schedule_hr_interview",schedule_hr_interview)
workflow.add_node("escalate_to_recruiter",escalate_to_recruiter)
workflow.add_node("reject_application",reject_application)
workflow.add_node("assess_skillset",assess_skillset)
workflow.add_edge(START,"categorize_experience")
workflow.add_edge("assess_skillset",END)
workflow.add_edge("escalate_to_recruiter",END)
workflow.add_edge("reject_application",END)
workflow.add_edge("schedule_hr_interview",END)

# %%
def route_app(state: State) -> str:
  if(state["skill_match"] == "Match"):
    return "schedule_hr_interview"
  elif(state["experience_level"] == "Senior-level"):
    return "escalate_to_recruiter"
  else:
    return "reject_application"
  
 

# %%

workflow.add_edge("categorize_experience", "assess_skillset")
workflow.add_conditional_edges("assess_skillset", route_app)
app = workflow.compile()
def run_candidate_screening(application:str):
    results = app.invoke({"application":application})
    return {
        "experience_level":results["experience_level"],
        "skill_match":results["skill_match"],
        "response":results["response"]
    }

# %%


# %%
from IPython.display import Image, display

display(
    Image(
        app.get_graph().draw_mermaid_png()
    )
)

# %%


# %%
# application_text = "I have 10 years of experience in software engineering "
# results = run_candidate_screening(application_text)
# print("\n Computed results")
# print(f"Application :{application_text}")
# print(f"Experience Level :{results["experience_level"]}")
# print(f"Skill match  :{results["skill_match"]}")
# print(f"response  :{results["response"]}")

# application_text = "I have 1 year of experience in software engineering with expertise in JAVA"
# results = run_candidate_screening(application_text)
# print("\n Computed results")
# print(f"Application :{application_text}")
# print(f"Experience Level :{results["experience_level"]}")
# print(f"Skill match  :{results["skill_match"]}")
# print(f"response  :{results["response"]}")

application_text = "I have experience in software engineering with expertise in Python"
results = run_candidate_screening(application_text)
print("\n Computed results")
print(f"Application :{application_text}")
print(f"Experience Level :{results["experience_level"]}")
print(f"Skill match  :{results["skill_match"]}")
print(f"response  :{results["response"]}")

