from langchain.prompts import PromptTemplate
from langchain.chains import LLMChain
from langchain_openai import ChatOpenAI
from pydantic import BaseModel, Field
from typing import List, Optional, Dict, Union, Any
import json
import os
from dotenv import load_dotenv

# Load OpenAI API Key
load_dotenv()
openai_api_key = os.getenv("OPENAI_API_KEY")


class ComponentOfInsight(BaseModel):
    Scenario: str
    User_Segment: str = Field(..., alias="User Segment")
    Outcome: str
    Action_Sequence: str = Field(..., alias="Action Sequence")
    Causation: str

class BarChartPlot(BaseModel):
    Description: str
    Filter: str
    Filter_description: str
    X_axis: str = Field(..., alias="X-axis")
    X_axis_description: str
    Y_axis: str = Field(..., alias="Y-axis")
    Y_axis_description: str
    Insight: str

class AlphaChain1Output(BaseModel):
    Component_of_Insight: ComponentOfInsight = Field(..., alias="Component of Insight")
    Bar_chart_plot: List[BarChartPlot] = Field(..., alias="Bar_chart_plot")
    
    class Config:
        extra = "ignore"


alpha1_template = """
I want you to take the provided insight about user behaviour and infer the relationship between user behavior and business outcomes in a given scenario from the perspective of a Senior Analyst in the gaming industry.

Your primary goal is to define plots with representative metrics to visualize  the relationship between user behavior and business outcomes in a given scenario as a comparison or trend plots to explain.
 
Instructions:


1. Use the input_insight to derive below components of the input_insight:
  - Scenario : What user situation is being described? (e.g., post-win streak, bonus exhaustion)
  - User profile : Who are these users? Specific user profile mentioned in the input_insight
  - Actions: What chain of behaviors leads to this outcome? (action1: wins, action2: deposit leading more games)
  - Outcome: What is the business metric impacted? (e.g., `avg_daily_deposit`)

2. Use the above components to define Representative Bar chart Plots:
Return a list of plots to represent
- how {{outcome}} vary across segments of users by {{actions}} with filtration of scenario as per actions and user profile
- how {{action2}} vary across segments of {{action1}} with filtration of scenario as per user profile or other actions (if any)

Include for each plot
Description: Details what does this plot represent
Filter: The metric to filter the data of scenarios with the underlying {{user profile}} and {{Actions}}
Filter_description: describe the metric used for filteraction  
X-axis: the metric to segment the users by {{actions}} within the filtered data
X_axis_description: describe the metric used for segmentation of users
Y-axis: the metric to present the variance of {{outcome}} or {{actions}} across segments
Y_axis_description: describe the metric used to show variation in {{outcome}} or {{actions}}
Insight: that is the expected pattern of variation in in y-axis metric across x-axis metrics
3. Make sure users filtered are part of segment in x-axis
4. Make sure there are atleast more than one segment in x-axis

!!Important: 
1. For impact of win/loss on actions for overall duration use win_ratio. (win_ratio>0 would be enough for users) 
2. For impact of win/loss on actions for a specific day use max_consecutive_loss or max_consecutive_win and win_ratio both 
3. For all outcome metrics use average per user (as segments will not be equal)
4. do not suggest any segment labels in x_axis and x_axis_description
Use this exact JSON structure for your response:
{{{{
 "Component of Insight": {{{{
   "Scenario": "description",
   "User Segment": "description",
   "Outcome": "description",
   "Action Sequence": "description",
   "Causation": "description"
 }}}},


"Bar_chart_plot":[{{{{
"Description": "description",
"Filter": "metric_name",
"Filter_description": "description",  
"X-axis": "metric_name",
"X_axis_description": "description",
"Y-axis": "metric_name",
"Y_axis_description": "description",
"Insight": "description"


}}}}, {{{{
"Description": "description",
"Filter": "metric_name",
"Filter_description": "description",  
"X-axis": "metric_name",
"X_axis_description": "description",
"Y-axis": "metric_name",
"Y_axis_description": "description",
"Insight": "description"
}}}}]
}}}}
<input>
{insight}
"""

alpha1_prompt = PromptTemplate(
    input_variables=["insight"],
    template=alpha1_template
)


def get_alpha1_chain():
    """Create and return the alpha1 chain."""
    llm = ChatOpenAI(model_name="gpt-4o-mini", temperature=0, openai_api_key=openai_api_key)
    return LLMChain(llm=llm, prompt=alpha1_prompt)


def run_alpha1_chain(insight: str) -> Dict:
    """Run the alpha1 chain with the given insight and return structured output."""
    try:
        # Create a new chain using the recommended RunnableSequence pattern
        llm = ChatOpenAI(model_name="gpt-4o-mini", temperature=0, openai_api_key=openai_api_key)
        chain = alpha1_prompt | llm

        # Get the raw output from the LLM
        raw_output = chain.invoke({"insight": insight}).content.strip()
        
        try:
            # Remove markdown code blocks if present
            cleaned_output = raw_output
            if raw_output.startswith("```json"):
                cleaned_output = raw_output.split("```")[1]
                if cleaned_output.startswith("json"):
                    cleaned_output = cleaned_output[4:]
            elif raw_output.startswith("```"):
                cleaned_output = raw_output.split("```")[1]
                
            result = json.loads(cleaned_output.strip())
            return result
            
        except json.JSONDecodeError as e:
            # Try to extract JSON from the text if it's embedded in other text
            import re
            json_pattern = r'\{[\s\S]*\}'
            match = re.search(json_pattern, raw_output)
            
            if match:
                try:
                    potential_json = match.group(0)
                    result = json.loads(potential_json)
                    return result
                except json.JSONDecodeError:
                    pass
            
            # If all parsing attempts fail, raise the original error
            raise e
            
    except Exception as e:
        return {
            "error": str(e),
            "error_type": type(e).__name__
        }
  

# insight = (
# "Players who withdraw to lock in profits exhibit low-frequency, cautious gameplay with no additional deposits post-withdrawal, indicating a subdued gameplay volume."
    
#     )
    
# output = run_alpha1_chain(insight)
# print(json.dumps(output, indent=2, ensure_ascii=False))