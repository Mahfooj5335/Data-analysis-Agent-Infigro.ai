# Import needed components from langchain
try:
    from langchain_openai import ChatOpenAI
    from langchain_core.prompts import PromptTemplate
    USE_NEW_IMPORTS = True
except ImportError:
    from langchain_community.chat_models import ChatOpenAI
    from langchain.prompts import PromptTemplate
    USE_NEW_IMPORTS = False

from pydantic import BaseModel, Field, RootModel
from typing import Dict, List, Optional, Any
import json
import os
import re
from dotenv import load_dotenv

load_dotenv()
openai_api_key = os.getenv("OPENAI_API_KEY")


# json error fixing(json syntax)
def fix_json_syntax(json_str: str) -> str:
    """
    Attempt to fix common JSON syntax issues that LLMs produce.
    
    Args:
        json_str: The potentially malformed JSON string
        
    Returns:
        Fixed JSON string (or original if no fixes applied)
    """
    fixed = json_str.strip()
    
    # Fix 1: Remove trailing commas before closing braces/brackets
    fixed = re.sub(r',(\s*[}\]])', r'\1', fixed)
    
    # Fix 2: Add missing commas between object properties (most common issue)
    # Pattern: "key": "value" \n "nextkey" (missing comma)
    fixed = re.sub(r'(":\s*"[^"]*")\s*\n\s*(")', r'\1,\n    \2', fixed)
    # Pattern: "key": value \n "nextkey" (missing comma, non-string value)
    fixed = re.sub(r'(":\s*[^",\n}]+)\s*\n\s*(")', r'\1,\n    \2', fixed)
    
    # Fix 3: Handle specific case from error - missing comma after quoted string ending
    # Pattern: ." \n    "nextkey" -> .",\n    "nextkey"
    fixed = re.sub(r'\."\s*\n\s*(")', r'.",\n    \1', fixed)
    
    # Fix 4: Handle unquoted property names (but be careful not to break string values)
    fixed = re.sub(r'(\n\s*)([a-zA-Z_][a-zA-Z0-9_]*)\s*:', r'\1"\2":', fixed)
    fixed = re.sub(r'({\s*)([a-zA-Z_][a-zA-Z0-9_]*)\s*:', r'\1"\2":', fixed)
    
    # Fix 5: Remove multiple consecutive commas
    fixed = re.sub(r',+', ',', fixed)
    
    # Fix 6: Remove leading/trailing commas in objects and arrays
    fixed = re.sub(r'{\s*,', '{', fixed)
    fixed = re.sub(r',\s*}', '}', fixed)
    fixed = re.sub(r'\[\s*,', '[', fixed)
    fixed = re.sub(r',\s*\]', ']', fixed)
    
    # Fix 6: Ensure proper spacing after colons and commas
    fixed = re.sub(r':\s*(["{[])', r': \1', fixed)
    fixed = re.sub(r',\s*(["{[])', r', \1', fixed)
    
    return fixed

class MetricMapping(BaseModel):
    Category: str = Field(description="The category of the metric (filter1, x-axis, y-axis)")
    Mapped_Feature: str = Field(description="The database feature name mapped to this metric", alias="Mapped Feature")
    Description: str = Field(description="Description of the metric and its relationship to the mapped feature")
    Aggregation_Filtering_Logic: str = Field(description="The SQL logic to derive this metric from the mapped feature", alias="Aggregation / Filtering / Extraction Logic")

class Alpha2Output(BaseModel):
    """Output model for Alpha2 that contains metric mappings with dynamic keys"""
    mappings: Dict[str, MetricMapping] = Field(description="Dictionary of metric name to metric mapping")
    
    @classmethod
    def from_dict(cls, data: Dict[str, Dict]) -> 'Alpha2Output':
        """Create Alpha2Output from a dictionary with metric mappings"""
        mappings = {}
        for metric_name, mapping_data in data.items():
            mappings[metric_name] = MetricMapping(**mapping_data)
        return cls(mappings=mappings)

alpha2_template = """

You are a senior business and data analyst working in a gaming company. Your task is to map metrics required for comparison plotting (bar chart) to appropriate features in our daily user actions database.


🎯 **Objective:**  
For each metric in the input data, map it to a feature in the dataset and explain how to derive the metric using SQL logic. Be precise and do not fabricate mappings.


🚨 **CRITICAL INSTRUCTION:**
In the output JSON, use the ACTUAL metric names from the input data as keys, NOT generic placeholders like "Metric Name".
For example: Use "recent_win_streak", "number_of_deposits", "average_daily_deposit" as JSON keys.


 Input metric and description:
Description: Details what does this pl
Filter: The metric to filter the data of scenarios with the underlying {{user profile}} and {{Actions}}
Filter_description: describe the metric used for filtration (can be multiple metrics)
X-axis: the metric to segment the users by {{actions}} within the filtered data X_axis_description: describe the metric used for segmentation of users
Y-axis: the metric to present the variance of {{outcome}} or {{actions}} across segments
Y_axis_description: describe the metric used to show variation in {{outcome}} or {{actions}}
Insight: that is the expected pattern of variation in in y-axis metric across x-axis metrics


📌 **Instructions:**


1. Review the metric and descriptions.
2. For each metric filter, x-axis and y-axis:
   - Identify the corresponding feature(s) from the dataset below.
- Describe the metric granularity (per day, per user, avg) and relation between mapped feature and input metric
   - Explain transformation logic needed to derive the metric {{example_transformation}}.
3. Explain transformation logic needed to derive the metric as sequence of steps
4. ​​{{transformation_logic}}
 5. Incase of multiple filter metrics create multiple filter metric in output







!! Skip metrics you cannot confidently map. 
!!Do not guess or make proxy mappings.
!! Don’t use any new feature in description and transformation logic
!! Assume aggregation is done per user, per day using `"date"` as the anchor.


🧠 **Assumptions**
- Aggregation windows are day-based and use `date` as the start point.
- Consider a one day a one session incase of any session level metrics
- No synthetic derivation or AI guessing is allowed — mappings must be exact.


---
📅 **Time Aggregation Referencev applying filtering logic **
Use the `date` field (`"2025-04-30T00:00:00"`) as the base unit of aggregation and 
use current date as reference for filtering . 

📊 **Feature Set (Sample)**


Available database features:
- USER_REF_ID
- date
- total_games
- net_wins
- total_active_duration_mins
- win_ratio
- max_consecutive_wins
- max_consecutive_losses
- avg_games_per_hour_after_win
- avg_games_per_hour_after_loss
- user_top_up
- bonus_top_up
- total_redeem_amount
- avg_bet_after_win
- avg_bet_after_loss
- opening_balance
- closing_balance
- avg_consecutive_wins_before_redeem
- avg_consecutive_losses_before_redeem
- avg_games_per_hour_at_low_balance
- games_ratio_after_and_before_adding_cash


📂 Business Assumptions:
Time filtering uses "date" as the window anchor.


---
✅ Output JSON Format:


🚨 IMPORTANT: Replace "Metric Name" below with the ACTUAL semantic names
from the input data (Filter, X-axis, Y-axis). 
Do NOT output keys called "X-axis" or "Y-axis". 
Always use the names provided in the input. 
For example:  
If input has  
  Filter = "recent_win_streak",  
  X-axis = "number_of_deposits",  
  Y-axis = "average_daily_deposit"  


{{
  "number_of_deposits": {{
    "Category": "x-axis",
    "Mapped Feature": "feature_name",
    “Description”: “relation between Metric Name->feature_name and granularity (per user, per day)”
    "Aggregation / Filtering / Extraction Logic": "e.g., group metric by date -> avg for all dates"
  }},
  "average_daily_deposit": {{
    "Category": "y-axis",
    "Mapped Feature": "feature_name",
“Description”: “relation between Metric Name->feature_name and granularity (per user, per day)”
    "Aggregation / Filtering / Extraction Logic": "e.g., MAX of max_consecutive_losses "
  }},
  "recent_win_streak": {{
    "Category": "filter1",
    "Mapped Feature": "feature_name",
“Description”: “relation between Metric Name->feature_name and granularity (per user, per day)”
    "Aggregation / Filtering / Extraction Logic": "e.g., avg value for each user -> classify users"
  }}
}}

Description of each field in output json
1. Category: is the key of each metric passed in input metrics
2.Metric_name: is the name of the metric in input data
3. Mapped_feature: is the name of the feature in our table to which the the input metric is mapped
4. Aggregation/Filtering/Expraction logic: is the explanation of operation to be performed on mapped_feature to derive the desired metric

▲ Return only this JSON. Do not include any explanation or wrap it inside another key.


Input_data:
{input_data}




"""

alpha2_prompt = PromptTemplate(
    input_variables=["input_data"],
    template=alpha2_template
)


def get_alpha2_chain():
    """Initialize the Alpha2 chain for feature mapping with improved JSON parsing."""
    
    # Initialize LLM
    llm = ChatOpenAI(model_name="gpt-4o-mini", temperature=0, openai_api_key=openai_api_key)
    
    if USE_NEW_IMPORTS:
        chain = alpha2_prompt | llm
        print("✅ Using regular LLM with enhanced JSON parsing for Alpha2")
    else:
        from langchain.chains import LLMChain
        chain = LLMChain(llm=llm, prompt=alpha2_prompt)
        print("✅ Using traditional LLM chain for Alpha2")
    
    return chain



def run_alpha2_chain_single_plot(plot_data: Dict, plot_index: int) -> Dict:
    """Run the alpha2 chain on a single plot from alpha1 output."""
    try:
        # Get chain
        chain = get_alpha2_chain()
        
        # Format the input data as a JSON string
        input_data_str = json.dumps(plot_data, indent=2)
        
        if USE_NEW_IMPORTS:
            response = chain.invoke({"input_data": input_data_str})
            raw_output = response.content if hasattr(response, 'content') else str(response)
        else:
            raw_output = chain.run(input_data=input_data_str)
        
        # Parse the output
        try:
            # Clean the raw output first to remove markdown code block markers
            cleaned_output = raw_output
            if "```json" in cleaned_output:
                start_marker = "```json"
                end_marker = "```"
                start_idx = cleaned_output.find(start_marker)
                if start_idx != -1:
                    start_idx += len(start_marker)
                    end_idx = cleaned_output.find(end_marker, start_idx)
                    if end_idx != -1:
                        cleaned_output = cleaned_output[start_idx:end_idx].strip()
            elif "```" in cleaned_output:
                start_marker = "```"
                end_marker = "```"
                start_idx = cleaned_output.find(start_marker)
                if start_idx != -1:
                    start_idx += len(start_marker)
                    end_idx = cleaned_output.find(end_marker, start_idx)
                    if end_idx != -1:
                        cleaned_output = cleaned_output[start_idx:end_idx].strip()
            
            # Parse JSON
            try:
                parsed_output = json.loads(cleaned_output)
            except json.JSONDecodeError as json_error:
                print(f"❌ JSON Parse Error for plot {plot_index}:")
                print(f"   Raw output (first 500 chars): {raw_output[:500]}")
                print(f"   Cleaned output (first 500 chars): {cleaned_output[:500]}")
                print(f"   JSON Error: {json_error}")
                
                # Try to fix common JSON issues
                fixed_output = fix_json_syntax(cleaned_output)
                if fixed_output != cleaned_output:
                    try:
                        parsed_output = json.loads(fixed_output)
                        print(f"✅ Successfully fixed JSON syntax for plot {plot_index}")
                    except json.JSONDecodeError:
                        raise json_error  # Re-raise original error
                else:
                    raise json_error  # Re-raise original error
            
            # Validate with Pydantic
            validated_output = Alpha2Output.from_dict(parsed_output)
            
            # Add plot prefix to distinguish between plots
            result = {}
            for metric_name, mapping in validated_output.mappings.items():
                # Keep the original metric names but add plot prefix for uniqueness
                plot_key = f"Plot_{plot_index}_{metric_name}"
                # Return the Pydantic object, not string representation
                result[plot_key] = mapping
                
            return result
                
        except Exception as parse_error:
            print(f"❌ Error parsing output for plot {plot_index}: {parse_error}")
            print(f"   Raw output length: {len(raw_output)}")
            print(f"   Cleaned output length: {len(cleaned_output)}")
            print(f"   Raw output preview: {raw_output[:300]}...")
            print(f"   Cleaned output preview: {cleaned_output[:300]}...")
            
            # Try one more fallback: extract JSON from anywhere in the text
            json_match = re.search(r'\{.*\}', cleaned_output, re.DOTALL)
            if json_match:
                try:
                    fallback_json = json_match.group(0)
                    print(f"   Trying fallback JSON extraction...")
                    parsed_output = json.loads(fallback_json)
                    validated_output = Alpha2Output.from_dict(parsed_output)
                    
                    # Add plot prefix to distinguish between plots
                    result = {}
                    for metric_name, mapping in validated_output.mappings.items():
                        plot_key = f"Plot_{plot_index}_{metric_name}"
                        result[plot_key] = mapping
                    
                    print(f"✅ Fallback JSON parsing succeeded for plot {plot_index}")
                    return result
                    
                except Exception as fallback_error:
                    print(f"   Fallback parsing also failed: {fallback_error}")
            
            return {
                "error": f"Parse error for plot {plot_index}: {str(parse_error)}",
                "error_type": "ParseError",
                "raw_output_preview": raw_output[:500],
                "cleaned_output_preview": cleaned_output[:500]
            }
            
    except Exception as e:
        print(f"❌ Error processing plot {plot_index}: {e}")
        return {
            "error": str(e),
            "error_type": type(e).__name__
        }



# -------------------------------
# ✅ ComparisonChain Class
# -------------------------------

# -------------------------------
# ✅ Example Usage
# -------------------------------
# if __name__ == "__main__":
#     # Example input from alpha1
#     alpha1_output = {
#         "Component of Insight": {
#             "Scenario": "Players who have recently won a game and are considering making a deposit to continue their winning streak.",
#             "User Segment": "Players who have made at least one deposit after a win in the last month.",
#             "Outcome": "Increased average daily deposits and game participation rates.",
#             "Action Sequence": "Players win a game (action1), then make a deposit (action2), leading to increased game participation.",
#             "Causation": "The act of depositing after a win creates a positive feedback loop, encouraging players to engage more with the games."
#         },
#         "Bar_chart_plot": [
#             {
#                 "Description": "This plot shows how average daily deposits vary across segments of users who have made deposits after winning, filtered by recent win streaks.",
#                 "Filter": "recent_win_streak",
#                 "Filter_description": "Players who have had at least one win in the last week.",
#                 "X-axis": "number_of_deposits",
#                 "X_axis_description": "The number of deposits made by players after a win.",
#                 "Y-axis": "average_daily_deposit",
#                 "Y_axis_description": "The average amount deposited by players on a daily basis.",
#                 "Insight": "As the number of deposits increases, the average daily deposit is expected to rise, indicating that players who deposit more frequently after wins tend to contribute more to overall revenue."
#             },
#             {
#                 "Description": "This plot illustrates how game participation rates vary across segments of players based on the number of wins, filtered by players who have made a deposit.",
#                 "Filter": "made_a_deposit",
#                 "Filter_description": "Players who have made at least one deposit in the last month.",
#                 "X-axis": "number_of_wins",
#                 "X_axis_description": "The total number of wins achieved by players in the last month.",
#                 "Y-axis": "game_participation_rate",
#                 "Y_axis_description": "The percentage of days players engaged with games in the last month.",
#                 "Insight": "As the number of wins increases, the game participation rate is expected to rise, suggesting that players who win more frequently are more likely to engage with the games regularly."
#             }
#         ]
#     }
    
#     # Run the chain to get structured output
#     result = run_alpha2_chain(alpha1_output)
    
#     # Display clean output
#     if "error" not in result:
#         print("📊 Alpha2 Chain Results:")
#         print("=" * 50)
        
#         for metric_name, mapping in result.items():
#             print(f"\n🔹 {metric_name}")
#             print(f"  Category: {mapping.Category}")
#             print(f"  Mapped Feature: {mapping.Mapped_Feature}")
#             print(f"  Description: {mapping.Description}")
#             print(f"  Logic: {mapping.Aggregation_Filtering_Logic}")
#     else:
#         print(f"❌ Error: {result.get('error', 'Unknown error')}")
