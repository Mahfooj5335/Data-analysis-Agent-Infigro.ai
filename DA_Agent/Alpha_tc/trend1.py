# Import needed components from langchain
from langchain.prompts import PromptTemplate
from langchain.chains import LLMChain
from langchain_openai import ChatOpenAI
from pydantic import BaseModel, Field
from typing import List, Optional, Dict, Union, Any
import json
import os
from dotenv import load_dotenv

# 🔐 Load OpenAI Key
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
    Segmentation_metric: str
    Segmentation_metric_description: str
    X_axis: str = Field(..., alias="X-axis")
    X_axis_description: str
    Y_axis: str = Field(..., alias="Y-axis")
    Y_axis_description: str
    Insight: str

class TrendlineChain1Output(BaseModel):
    Component_of_Insight: ComponentOfInsight = Field(..., alias="Component of Insight")
    trendline_plot: List[BarChartPlot] = Field(..., alias="trendline_plot")
    
    class Config:
        # This allows extra fields in case the LLM includes additional fields
        extra = "ignore"
 
 # prompt template

trendline_chain1_template = """I want you to take the provided insight about user behaviour and infer the relationship between user behavior and business outcomes in a given scenario from the perspective of a Senior Analyst in the gaming industry.

INPUT INSIGHT TO ANALYZE: {insight}

Your primary goal is to define trend line plots with representative metrics to visualize the relationship between user behavior and business outcomes over time_window in the given scenario to analyze.

CRITICAL: You must analyze the specific insight provided above. Do not create generic scenarios. Base your analysis strictly on the provided insight.






Instructions:




1. Carefully read and analyze the INPUT INSIGHT provided above. Extract the following components from the specific insight:
  - Scenario: What user situation is being described in the provided insight? (e.g., post-loss streak, bonus engagement, withdrawal behavior)
  - User profile: Who are these users based on the insight? Specific user profile mentioned in the insight
  - Actions: What chain of behaviors leads to this outcome according to the insight? (action1 -> action2 -> outcome)
  - Outcome: What is the business metric impacted according to the insight? (e.g., `avg_daily_deposit`, `gameplay_frequency`)

2. Use the above components extracted from the PROVIDED INSIGHT to define Representative Trendline Plots:
Return a list of plots to represent
- how {{outcome}} vary across segments of users, segmented by {{actions}} over time_window with filtration of scenario as per actions and user persona over time
- how {{action2}} vary across segments of users, segmented by {{action1}} over time_window with filtration of scenario as per user persona or other actions (if any)
Include for each plot
Description: Details what does this plot represent
Filter: The metric to filter the data with the underlying {{user profile}} and {{Actions}} of the scenario
Filter_description: describe the metric used for filteraction  
Segmentation_metric: the metric to segment the users by {{user persona}} or {{actions}} within the filtered data
Segmentation_metric_description: describe the metric used for segmentation of users

Y-axis: the metric to present the variance of {{outcome}} or {{actions}} across segments over the duration/timeline
Y_axis_description: describe the metric used to show variation in {{outcome}} or {{actions}}
X-axis:  Metric to represent timeline or duration window from reference point to represent how Y-axis metric vary across segment over the time_window (e.g., `days_since_bonus_granted`, date)
X_axis_description: describe the metric used for timeline or duration_window
Insight: that is the expected pattern of variation in in y-axis metric across x-axis metrics
3. Make sure users filtered are part of segment in x-axis


!! Important:
2. For impact of win/loss on actions for a specific day use max_consecutive_loss or max_consecutive_win and win_ratio both (win_ratio>0 for wins and win_ratio<0 for losses would be enough) 
3. For all outcome metrics use average per user (as segments will not be equal)
4. Make sure x-axis metric is only a time_duration metric not an action metric




Use this exact JSON structure for your response:
{{
 "Component of Insight": {{
   "Scenario": "description",
   "User Segment": "description",
   "Outcome": "description",
   "Action Sequence": "description",
   "Causation": "description"
 }},


"trendline_plot":[{{
"Description": "description",
"Filter": "metric_name",
"Filter_description": "description",  
“Segmentation_metric”: "metric_name",
“Segmentation_metric_description”: "description",
"X-axis": "metric_name",
"X_axis_description": "description",
"Y-axis": "metric_name",
"Y_axis_description": "description",
"Insight": "description"
}}, {{
"Description": "description",
"Filter": "metric_name",
"Filter_description": "description",  
“Segmentation_metric”: "metric_name",
“Segmentation_metric_description”: "description",
"X-axis": "metric_name",
"X_axis_description": "description",
"Y-axis": "metric_name",
"Y_axis_description": "description",
"Insight": "description"

}}]
}}

REMEMBER: Your response must be based entirely on the specific insight provided: {insight}

 """



# Create the PromptTemplate
trendline_chain1_prompt = PromptTemplate(
    input_variables=["insight"],
    template=trendline_chain1_template
)


def get_trendline_chain1():
    llm = ChatOpenAI(model_name="gpt-4o-mini", temperature=0, openai_api_key=openai_api_key)
    
    # chain creation
  
    return LLMChain(llm=llm, prompt=trendline_chain1_prompt)

def run_trendline_chain1(insight: str) -> Dict:
    """Run the trendline chain with the given insight and return structured output."""
    try:

        # Create a new chain using the recommended RunnableSequence pattern
        llm = ChatOpenAI(model_name="gpt-4o-mini", temperature=0, openai_api_key=openai_api_key)
        chain = trendline_chain1_prompt | llm


        # Get the raw output from the LLM
        raw_output = chain.invoke({"insight": insight}).content.strip()
        
       
        
        try:
            if not raw_output:
                print("❌ Raw output is empty!")
                raise json.JSONDecodeError("Empty output", "", 0)
            
            # Remove markdown code blocks if present
            cleaned_output = raw_output
            if raw_output.startswith("```json"):
                parts = raw_output.split("```")
                if len(parts) >= 2:
                    cleaned_output = parts[1]
                    if cleaned_output.startswith("json"):
                        cleaned_output = cleaned_output[4:]
                print("🔄 Removed ```json``` wrapper")
            elif raw_output.startswith("```"):
                parts = raw_output.split("```")
                if len(parts) >= 2:
                    cleaned_output = parts[1]
                print("🔄 Removed ``` wrapper")
            
            # Remove trailing ``` if present
            if cleaned_output.endswith("```"):
                cleaned_output = cleaned_output[:-3]
            
            # Additional cleaning: Extract JSON from first { to last }
            cleaned_output = cleaned_output.strip()
            first_brace = cleaned_output.find('{')
            last_brace = cleaned_output.rfind('}')
            
            if first_brace != -1 and last_brace != -1 and last_brace > first_brace:
                cleaned_output = cleaned_output[first_brace:last_brace + 1]
                print("🔄 Extracted JSON content from braces")
            
            
            import re
            
            # Remove any non-printable characters except newlines and tabs
            cleaned_v2 = ''.join(char for char in cleaned_output if char.isprintable() or char in '\n\t')
            
            # Fix potential quote issues
            cleaned_v2 = re.sub(r'[\u201c\u201d]', '"', cleaned_v2) 
            cleaned_v2 = re.sub(r'[\u2018\u2019]', "'", cleaned_v2)  
            
            # Normalize whitespace around JSON elements
            cleaned_v2 = re.sub(r'\s*:\s*', ': ', cleaned_v2)
            cleaned_v2 = re.sub(r'\s*,\s*', ', ', cleaned_v2)
            
            print(f"🔍 DEBUG - Cleaned v2 length: {len(cleaned_v2)}")
            
            
            result = json.loads(cleaned_v2)
            
            print("✅ Successfully parsed JSON output")
            
            # Validate with Pydantic
            try:
                parsed_output = TrendlineChain1Output.model_validate(result)
                
                return result
            except Exception as e:
                print(f"⚠️ Pydantic validation error: {str(e)}")
                return result
                
        except json.JSONDecodeError as e:
            print(f"⚠️ Failed to parse JSON: {str(e)}")
            print(f"Error location: line {e.lineno}, column {e.colno}, char {e.pos}")
            
            # Show the problematic area
            if e.pos < len(cleaned_output):
                start_pos = max(0, e.pos - 50)
                end_pos = min(len(cleaned_output), e.pos + 50)
                problematic_area = cleaned_output[start_pos:end_pos]
                print(f"🔍 Problematic area around char {e.pos}:")
                print(f"'{problematic_area}'")
                print(f"Error at position marked with >>>HERE<<<")
                error_marked = cleaned_output[:e.pos] + ">>>HERE<<<" + cleaned_output[e.pos:]
                print(error_marked[start_pos:end_pos+10])
            
            # Try to extract JSON from the text if it's embedded in other text
            import re
            json_pattern = r'\{[\s\S]*\}'
            match = re.search(json_pattern, cleaned_output)
            
            if match:
                try:
                    potential_json = match.group(0)
                    print(f"🔄 Trying to parse extracted JSON (length: {len(potential_json)})")
                    result = json.loads(potential_json)
                    print("✅ Successfully extracted and parsed embedded JSON")
                    
                    # Validate with Pydantic
                    try:
                        parsed_output = TrendlineChain1Output.parse_obj(result)
                        print("✅ Output successfully validated with Pydantic")
                        return result
                    except Exception as e:
                        print(f"⚠️ Pydantic validation error: {str(e)}")
                        return result
                        
                except json.JSONDecodeError as nested_e:
                    print(f"❌ Failed to parse extracted JSON: {str(nested_e)}")
            
            # Try one more time with manual cleanup
            try:
                # Remove any control characters and fix common issues
                import string
                clean_chars = ''.join(char for char in cleaned_output if char in string.printable)
                result = json.loads(clean_chars)
                print("✅ Successfully parsed after character cleanup")
                return result
            except json.JSONDecodeError:
                print("❌ All JSON parsing attempts failed")
            
            return {"error": "Failed to parse JSON output"}
            
    except Exception as e:
        print(f"❌ Error running trendline chain: {str(e)}")
        return {
            "error": str(e),
            "error_type": type(e).__name__
        }

# if __name__ == "__main__":
#     insight_text = (
#         "Users who withdraw and then engage with bonus offers tend to increase gameplay frequency shortly after cashing out, driven by time-sensitive offers."
#     )  
#     # Run the chain to get structured output
#     output = run_trendline_chain1(insight_text)
    
#     # Output the results
#     print("\n📊 Final Trendline Output:")
#     print(json.dumps(output, indent=2))