
import os
from typing import Dict, Any, Optional
from langchain.prompts import ChatPromptTemplate
from langchain.chat_models import init_chat_model
from dotenv import load_dotenv

from alpha3 import process_single_combination_alpha3
from alpha_plot_classif import classify_single_plot

# # Load environment variables
load_dotenv()

def select_and_execute_segmentation_prompt(
    behavior_analyzed: str,
    x_metric: str,
    x_input_feature: str,
    x_agg_logic: str,
    plot_type: str,
    filter_column: str = "",
    filter_logic: str = ""
) -> str:
    """
    Main function that:
    1. Selects the appropriate prompt template based on plot classification
    2. Executes the prompt with LLM to generate segmentation steps output
    
    Args:
        behavior_analyzed: Behavior type (overall or state_based)
        x_metric: X-axis metric name
        x_input_feature: X-axis input column
        x_agg_logic: X-axis aggregation logic
        plot_type: Plot type (value_boundaries or binary_value) - REQUIRED
        filter_column: Filter column name (optional)
        filter_logic: Filter logic (optional)
        
    Returns:
        str: Generated segmentation steps output from the selected prompt
    """
    
    # Use the passed parameters directly
    behavior_analyzed = behavior_analyzed.lower()
    plot_type = plot_type.lower()
    
    classification_condition = f"{behavior_analyzed}|{plot_type}"
    print(f"🔍 Plot Classification: {classification_condition}")
    
    # Select appropriate template based on behavior_analyzed and plot_type
    if behavior_analyzed == "overall" and plot_type == "value_boundaries":
        template_type = "overall|value_boundaries"
        print("✅ Selected: overall|value_boundaries template")
        template = _get_overall_value_boundaries_template()
    elif behavior_analyzed == "state_based" and plot_type == "value_boundaries":
        template_type = "state_based|value_boundaries"
        print("✅ Selected: state_based|value_boundaries template")
        template = _get_state_based_value_boundaries_template()
    elif behavior_analyzed == "overall" and plot_type == "binary_value":
        template_type = "overall|binary_value"
        print("✅ Selected: overall|binary_value template")
        template = _get_overall_binary_value_template()
    elif behavior_analyzed == "state_based" and plot_type == "binary_value":
        template_type = "state_based|binary_value"
        print("✅ Selected: state_based|binary_value template")
        template = _get_state_based_binary_value_template()
    else:
        template_type = "default|overall|value_boundaries"
        print(f"⚠️ Unknown classification {classification_condition}, using default: overall|value_boundaries")
        template = _get_overall_value_boundaries_template()
    
    # Initialize LLM
    try:
        llm = init_chat_model("gpt-4o-mini", model_provider="openai")
        print(" LLM initialized successfully")
    except Exception as e:
        print(f"❌ Error initializing LLM: {e}")
        return "Error: Could not initialize LLM"
    
    # Format the prompt with input values
    try:
        formatted_prompt = template.format_prompt(
            x_metric=x_metric,
            x_agg_logic=x_agg_logic,
            x_input_feature=x_input_feature,
            filter_column=filter_column,
            filter_logic=filter_logic
        )
        
        print("📝 Prompt formatted successfully")
        
        # Execute the prompt with LLM
        response = llm.invoke(formatted_prompt)
        
        print("✅ Segmentation steps generated successfully")
        
        # Return both the steps content and metadata
        return {
            "steps_content": response.content,
            "template_info": {
                "template_type": template_type,
                "classification_condition": classification_condition,
                "parameters_used": {
                    "behavior_analyzed": behavior_analyzed,
                    "x_metric": x_metric,
                    "x_input_feature": x_input_feature,
                    "x_agg_logic": x_agg_logic,
                    "plot_type": plot_type,
                    "filter_column": filter_column,
                    "filter_logic": filter_logic
                }
            }
        }
        
    except Exception as e:
        print(f"❌ Error executing prompt: {e}")
        return {
            "steps_content": f"Error: {str(e)}",
            "template_info": {
                "template_type": "error",
                "classification_condition": f"{behavior_analyzed}|{plot_type}",
                "error": str(e)
            }
        }
        return f"Error: Could not generate segmentation steps - {str(e)}"


def _get_overall_value_boundaries_template() -> ChatPromptTemplate:
    """
    Template for overall|value_boundaries classification.
    This is for segmentation and outcome relation aggregated across a defined duration.
    """
    return ChatPromptTemplate.from_messages([
    ("system",
     """You are a prompt engineer. Do not write SQL code. Instead, provide step-by-step instructions in plain English that explain how the SQL should be structured.
The steps will be used by the query_generator agent to derive distribution metrics of the given segmentation metric to derive possible ranges/value_boundaries for plotting histogram plot.



**Input format:**
- X-axis Metric: '{{x_metric}}'
- X-axis Input Column: '{{x_input_feature}}'
- X-axis Aggregation Logic: {{x_agg_logic}}
- Filter Column: '{{filter_column}}'
- Filter Logic: {{filter_logic}}


Note: If the logic says "grouped by date per user", then assume to include explanation that metric should be aggregated daily and then again per user.


📋 Output Prompt Template
Step-1
Create a filter_data table by selecting the following columns from the user_table: {{x_input_feature}}, user_ref_id, date
Apply the filters : {{filter_logic}} on the column {{filter_column}} 
In case of more than one filter, apply multiple filters.
(Remove this step in the final prompt if no filter is provided.)

Step-2
Create the x_axis table by deriving the  {{x_metric}} per user, using {{x_input_feature}} from filter_data.
Apply the aggregation logic: {{x_agg_logic}}
(Remember to include the rule in the final prompt: group by date per user → then aggregate per user if specified.)

Step-3
Create a final_distribution_metrics table to calculate the mean, median, std, min, max,Percentiles (10th, 25th, 50th, 75th, 90th)  of the segmentation metric {{x_metric}} from the x_axis table.

Instruction:
- Populate variable fields in the output prompt template based on the values in input_data
- Retain the prompt template, and refine the aggregation logic in steps applicable as sequence of steps
- Return the final prompt with 3 steps which can be used directly by downstream query generation agents
- while grouping by in step 2  do not craete any segments 
 make sure only one row is returned in step 3






!!! Don't return sql query in output, only return output prompt template with sequence of steps, with explanation of how to generate the sql !!!


✅ Notes:
- If no filter object is provided in the input, skip Step 1 and begin with all users from the original table.
- Follow the aggregation rules strictly: per day per user → aggregate per user, unless explicitly stated otherwise.
"""),
   
    ("user",
     """Use the following input to generate a 3-step logical prompt for a SQL query generation agent. Your response should only describe steps in natural language, as instructions. Do NOT write any actual SQL:




- X-axis Metric: '{x_metric}'
- X-axis Aggregation Logic: {x_agg_logic}
- X-axis Input Column: '{x_input_feature}'
- Filter Column: '{filter_column}'
- Filter Logic: {filter_logic}
""")
])



def _get_state_based_value_boundaries_template() -> ChatPromptTemplate:
    """
    Template for state_based|value_boundaries classification.
    This is for segmentation and outcome relation of user behavior on specific events or days.
    """
    return  ChatPromptTemplate.from_messages([
    ("system",
     """You are a prompt engineer. Do not write SQL code. Instead, provide step-by-step instructions in plain English that explain how the SQL should be structured.
The steps will be used by the query_generator agent to derive distribution metrics of the given segmentation metric to derive possible ranges/value_boundaries for plotting histogram plot.



**Input format:**
- X-axis Metric: '{{x_metric}}'
- X-axis Input Column: '{{x_input_feature}}'
- X-axis Aggregation Logic: {{x_agg_logic}}
- Filter Column: '{{filter_column}}'
- Filter Logic: {{filter_logic}}






📋 Output Prompt Template
Step-1
Create a filter_data table by selecting the following columns from the user_table: {{x_input_feature}}, user_ref_id, date
Apply the filters : {{filter_logic}} on the column {{filter_column}} 
In case of more than one filter, apply multiple filters.
(Remove this step in the final prompt if no filter is provided.)

Step-2
Create the x_axis table by deriving the  {{x_metric}} per user per date, using {{x_input_feature}} from filter_data.
Apply the aggregation logic: {{x_agg_logic}}
(Remember to include the rule in the final prompt: group by date per user )

Step-3
Create a final_distribution_metrics table to calculate the mean, median, std, min, max,Percentiles (10th, 25th, 50th, 75th, 90th)  of the segmentation metric {{x_metric}} from the x_axis table.

Instruction:
- Populate variable fields in the output prompt template based on the values in input_data
- Retain the prompt template, and refine the aggregation logic in steps applicable as sequence of steps
- Return the final prompt with 3 steps which can be used directly by downstream query generation agents
- while grouping by in step 2  do not craete any segments 
 make sure only one row is returned in step 3







!!! Don't return sql query in output, only return output prompt template with sequence of steps, with explanation of how to generate the sql !!!


✅ Notes:
- If no filter object is provided in the input, skip Step 1 and begin with all users from the original table.
- Follow the aggregation rules strictly: per day per user, unless explicitly stated otherwise.
"""),
   
    ("user",
     """Use the following input to generate a 3-step logical prompt for a SQL query generation agent. Your response should only describe steps in natural language, as instructions. Do NOT write any actual SQL:




- X-axis Metric: '{x_metric}'
- X-axis Aggregation Logic: {x_agg_logic}
- X-axis Input Column: '{x_input_feature}'
- Filter Column: '{filter_column}'
- Filter Logic: {filter_logic}
""")
])



def _get_overall_binary_value_template() -> ChatPromptTemplate:
    """
    Template for overall|binary_value classification.
    This is for binary segmentation (yes/no, high/low) aggregated across a defined duration.
    """
    return ChatPromptTemplate.from_messages([
    ("system",
     """You are a prompt engineer. Do not write SQL code. Instead, provide step-by-step instructions in plain English that explain how the SQL should be structured.
The steps will be used by the query_generator agent to derive distribution metrics of the given segmentation metric to derive possible ranges/value_boundaries for plotting histogram plot.



**Input format:**
- X-axis Metric: '{{x_metric}}'
- X-axis Input Column: '{{x_input_feature}}'
- Filter Column: '{{filter_column}}'
- Filter Logic: {{filter_logic}}


Note: If the logic says "grouped by date per user", then assume to include explanation that metric should be aggregated daily and then again per user.


📋 Output Prompt Template
Step-1
Create a filter_data table by selecting the following columns from the user_table: {{x_input_feature}}, user_ref_id, date
Apply the filters : {{filter_logic}} on the column {{filter_column}} 
In case of more than one filter, apply multiple filters.
(Remove this step in the final prompt if no filter is provided.)

Step-2
Create the x_axis table by deriving the  {{x_metric}} per user, using {{x_input_feature}} from filter_data.
Apply the aggregation logic: group by date per user → then aggregate per user
Remember: Do not convert  {{x_metric}} to binary value use the actual value

Step-3
Create a final_distribution_metrics table to calculate the mean, median, std, min, max,Percentiles (10th, 25th, 50th, 75th, 90th)  of the segmentation metric {{x_metric}} from the x_axis table.

Instruction:
- Populate variable fields in the output prompt template based on the values in input_data
- Retain the prompt template, and refine the aggregation logic in steps applicable as sequence of steps
- Return the final prompt with 3 steps which can be used directly by downstream query generation agents
- while grouping by in step 2  do not craete any segments 
 make sure only one row is returned in step 3







!!! Don't return sql query in output, only return output prompt template with sequence of steps, with explanation of how to generate the sql !!!


✅ Notes:
- If no filter object is provided in the input, skip Step 1 and begin with all users from the original table.
- Follow the aggregation rules strictly: per day per user → aggregate per user, unless explicitly stated otherwise.
"""),
   
    ("user",
     """Use the following input to generate a 3-step logical prompt for a SQL query generation agent. Your response should only describe steps in natural language, as instructions. Do NOT write any actual SQL:




- X-axis Metric: '{x_metric}'
- X-axis Input Column: '{x_input_feature}'
- Filter Column: '{filter_column}'
- Filter Logic: {filter_logic}
""")
])




def _get_state_based_binary_value_template() -> ChatPromptTemplate:
    """
    Template for state_based|binary_value classification.
    This is for binary segmentation of user behavior on specific events or days.
    """
    return ChatPromptTemplate.from_messages([
    ("system",
     """You are a prompt engineer. Do not write SQL code. Instead, provide step-by-step instructions in plain English that explain how the SQL should be structured.
The steps will be used by the query_generator agent to derive distribution metrics of the given segmentation metric to derive possible ranges/value_boundaries for plotting histogram plot.



**Input format:**
- X-axis Metric: '{{x_metric}}'
- X-axis Input Column: '{{x_input_feature}}'
- Filter Column: '{{filter_column}}'
- Filter Logic: {{filter_logic}}






📋 Output Prompt Template
Step-1
Create a filter_data table by selecting the following columns from the user_table: {{x_input_feature}}, user_ref_id, date
Apply the filters : {{filter_logic}} on the column {{filter_column}} 
In case of more than one filter, apply multiple filters.
(Remove this step in the final prompt if no filter is provided.)

Step-2
Create the x_axis table by deriving the  {{x_metric}} per user per date, using {{x_input_feature}} from filter_data.
Apply the aggregation logic: group by date per user
Remember: Do not convert  {{x_metric}} to binary value use the actual value

Step-3
Create a final_distribution_metrics table to calculate the mean, median, std, min, max,Percentiles (10th, 25th, 50th, 75th, 90th)  of the segmentation metric {{x_metric}} from the x_axis table.

Instruction:
- Populate variable fields in the output prompt template based on the values in input_data
- Retain the prompt template, and refine the aggregation logic in steps applicable as sequence of steps
- Return the final prompt with 3 steps which can be used directly by downstream query generation agents
- while grouping by in step 2  do not craete any segments 
 make sure only one row is returned in step 3






!!! Don't return sql query in output, only return output prompt template with sequence of steps, with explanation of how to generate the sql !!!


✅ Notes:
- If no filter object is provided in the input, skip Step 1 and begin with all users from the original table.
- Follow the aggregation rules strictly: per day per user, unless explicitly stated otherwise.
"""),
   
    ("user",
     """Use the following input to generate a 3-step logical prompt for a SQL query generation agent. Your response should only describe steps in natural language, as instructions. Do NOT write any actual SQL:




- X-axis Metric: '{x_metric}'
- X-axis Input Column: '{x_input_feature}'
- Filter Column: '{filter_column}'
- Filter Logic: {filter_logic}
""")
])




def select_and_execute_segmentation_prompt_single_combination(
    behavior_analyzed: str,
    x_metric: str,
    x_input_feature: str,
    x_agg_logic: str,
    plot_type: str,
    filter_column: str = "",
    filter_logic: str = ""
) -> dict:
    """
    Process segmentation steps for a SINGLE combination with individual parameters (TRUE parallel processing).
    
    Args:
        behavior_analyzed: Behavior type (overall or state_based) for ONE combination
        x_metric: X-axis metric name for ONE combination
        x_input_feature: X-axis input column for ONE combination
        x_agg_logic: X-axis aggregation logic for ONE combination
        plot_type: Plot type (value_boundaries or binary_value) - REQUIRED
        filter_column: Filter column name (optional)
        filter_logic: Filter logic (optional)
        
    Returns:
        dict: Dictionary containing generated segmentation steps and template metadata
    """
    try:
        print("🔄 Processing segmentation steps for SINGLE combination with individual parameters...")
        
        # Call the main function directly with individual values (no dictionary extraction needed!)
        return select_and_execute_segmentation_prompt(
            behavior_analyzed=behavior_analyzed,
            x_metric=x_metric,
            x_input_feature=x_input_feature,
            x_agg_logic=x_agg_logic,
            plot_type=plot_type,
            filter_column=filter_column,
            filter_logic=filter_logic
        )
        
    except Exception as e:
        error_msg = f"Error in SINGLE combination segmentation steps processing: {str(e)}"
        print(f"❌ {error_msg}")
        return {
            "steps_content": f"Error: {error_msg}",
            "template_info": {
                "template_type": "error",
                "classification_condition": f"{behavior_analyzed}|{plot_type}",
                "error": error_msg
            }
        }

