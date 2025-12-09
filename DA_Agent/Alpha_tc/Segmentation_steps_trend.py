"""
Segmentation Steps for Trendline Pipeline

This module generates segmentation steps for trendline analysis based on plot classification.
It provides dynamic prompt templates for generating segmentation analysis steps that will be used
to create SQL queries for distribution analysis in trendline plots.
"""

import os
from typing import Dict, Any, Optional
from langchain.prompts import ChatPromptTemplate
from langchain.chat_models import init_chat_model
from dotenv import load_dotenv

# Load environment variables
load_dotenv()

def select_and_execute_segmentation_prompt_trend(
    segmentation_column: str,
    segmentation_logic: str,
    segmentation_metric: str,
    feature_name: str = "",
    filter_1_input_column: str = "",
    filter_1_Metric: str = "",
    filter_1_Logic: str = "",
    filter_2_input_column: str = "",
    filter_2_Metric: str = "",
    filter_2_Logic: str = ""
) -> Dict[str, Any]:
    """
    Main function that:
    1. Uses the trendline segmentation prompt template
    2. Executes the prompt with LLM to generate segmentation steps output for trendline
    
    Args:
        segmentation_column: Column used for segmentation (e.g., 'bonus_top_up')
        segmentation_logic: Logic to derive segmentation metric (e.g., 'by user level')
        segmentation_metric: Derived metric name (e.g., 'user_engagement_level')
        feature_name: Filter column name (optional)
        filter_logic: Filter logic (optional)
        
    Returns:
        Dict: Generated segmentation steps output with template info
    """
    
    print(f"🔍 Trendline Segmentation Parameters:")
    print(f"   Segmentation Column: {segmentation_column}")
    print(f"   Segmentation Logic: {segmentation_logic}")
    print(f"   Segmentation Metric: {segmentation_metric}")
    print(f"   Filter Column: {feature_name}")
    print(f"   Filter 1 Column: {filter_1_input_column}")
    print(f"   Filter 1 Metric: {filter_1_Metric}")
    print(f"   Filter 1 Logic: {filter_1_Logic}")
    print(f"   Filter 2 Column: {filter_2_input_column}")
    print(f"   Filter 2 Metric: {filter_2_Metric}")
    print(f"   Filter 2 Logic: {filter_2_Logic}")
    
    # Get the trendline segmentation template
    template = _get_trendline_segmentation_template()
    
    # Initialize LLM
    try:
        llm = init_chat_model("gpt-4o-mini", model_provider="openai")
    except Exception as e:
        return {"error": f"Failed to initialize LLM: {str(e)}"}
    
    # Format the prompt with input values
    try:
        # Format the template with explicit filter placeholders
        formatted_prompt = template.format_prompt(
            segmentation_column=segmentation_column,
            segmentation_logic=segmentation_logic,
            segmentation_metric=segmentation_metric,
            feature_name=feature_name,
            filter_1_column=filter_1_input_column,
            filter_1_metric=filter_1_Metric,
            filter_1_logic=filter_1_Logic,
            filter_2_column=filter_2_input_column,
            filter_2_metric=filter_2_Metric,
            filter_2_logic=filter_2_Logic
        )
        
        print("📝 Prompt formatted successfully")
        
        # Execute the prompt with LLM
        response = llm.invoke(formatted_prompt)
        
        # Extract content from response
        steps_content = response.content if hasattr(response, 'content') else str(response)
        
        # Create response with template info
        result = {
            "steps_content": steps_content,
            "template_info": {
                "template_type": "trendline_segmentation",
                "classification_condition": "trendline_segmentation",
                "parameters_used": {
                    "segmentation_column": segmentation_column,
                    "segmentation_logic": segmentation_logic,
                    "segmentation_metric": segmentation_metric,
                    "feature_name": feature_name,
                    "filter_1_input_column": filter_1_input_column,
                    "filter_1_Metric": filter_1_Metric,
                    "filter_1_Logic": filter_1_Logic,
                    "filter_2_input_column": filter_2_input_column,
                    "filter_2_Metric": filter_2_Metric,
                    "filter_2_Logic": filter_2_Logic
                }
            },
            "status": "success"
        }
        
        print(f"✅ Trendline segmentation steps generated successfully")
        return result
        
    except Exception as e:
        error_msg = f"Error generating trendline segmentation steps: {str(e)}"
        print(f"❌ {error_msg}")
        return {
            "error": error_msg,
            "status": "error"
        }


def _get_trendline_segmentation_template() -> ChatPromptTemplate:
    """
    Template for trendline segmentation steps generation.
    This template generates steps for trendline segmentation analysis.
    """
    return ChatPromptTemplate.from_messages([
    ("system",
     """You are a prompt engineer. Do not write SQL code. Instead, provide step-by-step instructions in plain English that explain how the SQL should be structured.
The steps will be used by the query_generator agent to derive distribution metrics of the given segmentation metric to derive possible ranges/value_boundaries for plotting histogram plot.



**Input format:**
- Segmentation Input Column: {{segmentation_column}}
- Segmentation Logic: {{segmentation_logic}}
- Segmentation metric: {{segmentation_metric}} (derive it based on {{segmentation_column}} and {{segmentation_logic}})
 - filter_1_input_column: {{filter_1_column}}
 - filter_1_Metric: {{filter_1_metric}}
 - filter_1_Logic: {{filter_1_logic}}
 - filter_2_input_column: {{filter_2_column}}
 - filter_2_Metric: {{filter_2_metric}}
 - filter_2_Logic: {{filter_2_logic}}


Note: If the logic says "grouped by date per user", then assume to include explanation that metric should be aggregated daily and then again per user.


📋 Output Prompt Template
Step-1
Create a filter_data table by selecting the following columns from the user_table: {{segmentation_column}}, user_ref_id, date
Apply the filters : {{filter_1_logic}} on the column {{filter_1_column}}  and {{filter_2_logic}}
 on the column {{filter_2_column}}
 
 
In case of more than one filter, apply multiple filters.
(Remove this step in the final prompt if no filter is provided.)

Step-2
Create the x_axis table by deriving the segmentation metric {{segmentation_metric}} per user, using {{segmentation_column}} from filter_data.
Apply the aggregation logic: {{segmentation_logic}}
 (Remember to include the rule in final prompt: group by user)

Step-3
Create a final_distribution_metrics table to calculate the mean, median, std, min, max,Percentiles (10th, 25th, 50th, 75th, 90th)  of the segmentation metric {{segmentation_metric}} from the x_axis table.

Instruction:
- Populate variable fields in the output prompt template based on the values in input_data
- Retain the prompt template, and refine the aggregation logic in steps applicable as sequence of steps
- Return the final prompt with 3 steps which can be used directly by downstream query generation agents


!!! Don't return sql query in output, only return output prompt template with sequence of steps, with explanation of how to generate the sql !!!


✅ Notes:
- If no filter object is provided in the input, skip Step 1 and begin with all users from the original table.
- Follow the aggregation rules strictly: per day per user → aggregate per user, unless explicitly stated otherwise.

"""),
       
    ("user",
     """Use the following input to generate a 3-step logical prompt for a SQL query generation agent. Your response should only describe steps in natural language, as instructions. Do NOT write any actual SQL:


- Segmentation Input Column: '{segmentation_column}'
- Segmentation Logic: {segmentation_logic}
- Segmentation metric: '{segmentation_metric}'
- filter_1_input_column: '{filter_1_column}'
- filter_1_Metric: '{filter_1_metric}'
- filter_1_Logic: '{filter_1_logic}'
- filter_2_input_column: '{filter_2_column}'
- filter_2_Metric: '{filter_2_metric}'
- filter_2_Logic: '{filter_2_logic}'
""")
    ])


# For single combination processing (parallel processing support)
def select_and_execute_segmentation_prompt_single_combination_trend(
    segmentation_column: str,
    segmentation_logic: str,
    segmentation_metric: str,
    feature_name: str = "",
    filter_1_input_column: str = "",
    filter_1_Metric: str = "",
    filter_1_Logic: str = "",
    filter_2_input_column: str = "",
    filter_2_Metric: str = "",
    filter_2_Logic: str = ""
) -> dict:
    """
    Process a single trendline combination for segmentation steps generation.
    Optimized for parallel processing.
    
    Args:
        segmentation_column: Column used for segmentation
        segmentation_logic: Logic to derive segmentation metric
        segmentation_metric: Derived metric name
        feature_name: Filter column name (optional)
        filter_logic: Filter logic (optional)
        
    Returns:
        Dict containing segmentation steps and metadata
    """
    
    return select_and_execute_segmentation_prompt_trend(
        segmentation_column=segmentation_column,
        segmentation_logic=segmentation_logic,
        segmentation_metric=segmentation_metric,
        feature_name=feature_name,
        filter_1_input_column=filter_1_input_column,
        filter_1_Metric=filter_1_Metric,
        filter_1_Logic=filter_1_Logic,
        filter_2_input_column=filter_2_input_column,
        filter_2_Metric=filter_2_Metric,
        filter_2_Logic=filter_2_Logic
    )
