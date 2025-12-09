# alpha4_dynamic.py - Dynamic SQL Step Generator for Alpha3 Output
# Production-ready version with dynamic prompt selection and label ranges integration

import os
from typing import Dict, List, Any
from dotenv import load_dotenv
from langchain.prompts import PromptTemplate, ChatPromptTemplate
from langchain_openai import ChatOpenAI
from langchain_core.output_parsers import StrOutputParser

load_dotenv()
openai_api_key = os.getenv("OPENAI_API_KEY")

llm = ChatOpenAI(model="gpt-4o-mini", temperature=0, openai_api_key=openai_api_key)


# Template for "overall" classification
SQL_PLAN_TEMPLATE_OVERALL = ChatPromptTemplate.from_messages([
    ("system",
     """You are a prompt engineer generating structured natural language instructions for a downstream SQL query generator. Do not write SQL code. Instead, provide step-by-step instructions in plain English that explain how the SQL should be structured.


**Input format:**
- Y-axis Metric: '{{y_column}}'
- Y-axis Input Column: '{{y_input_feature}}'
- Y-axis Aggregation Logic: {{y_agg_logic}}


- X-axis Metric: '{{x_metric}}'
- X-axis Input Column: '{{x_input_feature}}'
- X-axis Aggregation Logic: {{x_agg_logic}}


- Filter Column: '{{filter_column}}'
- Filter Logic: {{filter_logic}}

- Label Ranges: {{label_ranges}}


**Generate the plan using this structure:**


🔁 Field Descriptions
y_column: Metric to be plotted on the Y-axis (e.g., Average Daily Deposit).
y_input_feature: Raw feature used to derive the Y-axis metric.
x_metric: Metric used to segment users, plotted along the X-axis (e.g., Game Participation Rate).
x_input_feature: Raw feature used to derive the X-axis segmentation metric.
filter_column: Feature used for filtering users (optional).
x_agg_logic / y_agg_logic: Logic to compute the respective metrics per user.
filter_logic: Logic to filter user using respective metric


Note: If the logic says "grouped by date per user", then assume to include explanation that metric should be aggregated daily and then again per user.


📋 Output Prompt Template
Step 1:
Create a filter_data table by selecting the following columns from the user_table: {{y_input_feature}}, {{x_input_feature}}, user_ref_id, date
Apply the filter: {{filter_logic}} on the column {{filter_column}}
In case of more than one filter, apply multiple filters
use todays date as 2025-05-10

(Remove this step in the final prompt if no filter is provided.)


Step 2:
Create the x_axis table by deriving the segmentation metric {{x_metric}} per user, using {{x_input_feature}} from filter_data.
Apply the aggregation logic: {{x_agg_logic}}
(Remember to include the rule in the final prompt: group by date per user → then aggregate per user if specified.)


Step 3:
Create the y_axis table by deriving the output metric {{y_column}} per user, using {{y_input_feature}} from filter_data.
Apply the aggregation logic: {{y_agg_logic}}
(Same aggregation convention as above.)






Step 4:
Create a user_label table from x_axis.
Assign a segment_label to each user based on the value of {{x_metric}}:
{label_ranges}


Step 5:
Create a final_user table by joining the user_label table with the y_axis table on user_ref_id.
Also assign segment_type = '{{x_metric}}' (use as constant string, not column values)

Step 6:
Return result of Group by segment label and segment type on final_user table to derive {{y_column}}, count of distinct user_ref_id
Include appropriate aggregation rules {{y_agg_logic}} in the prompt (e.g., SUM, AVG) for {{y_column}}.


Instruction:
- Populate variable fields in the output prompt template based on the values in input_data
- Retain the prompt template, and refine the aggregation logic in steps applicable as sequence of steps
- Return the final prompt with 7 steps which can be used directly by downstream query generation agents


**Dependency Rule:** If the 'Y-axis Aggregation Logic' depends on a column created in the X-axis step, Step 3 must use the 'x_axis' table as its source. Otherwise, Step 3 uses the table from Step 1.


!!! Don't return sql query in output, only return output prompt template with sequence of steps, with explanation of how to generate the sql !!!


✅ Notes:
- If no filter object is provided in the input, skip Step 1 and begin with all users from the original table.
- Follow the aggregation rules strictly: per day per user → aggregate per user, unless explicitly stated otherwise.
"""),
   
    ("user",
     """Use the following input to generate a 7-step logical prompt for a SQL query generation agent. Your response should only describe steps in natural language, as instructions. Do NOT write any actual SQL:


- Y-axis Metric: '{y_column}'
- Y-axis Aggregation Logic: {y_agg_logic}
- Y-axis Input Column: '{y_input_feature}'
- X-axis Metric: '{x_metric}'
- X-axis Aggregation Logic: {x_agg_logic}
- X-axis Input Column: '{x_input_feature}'
- Filter Column: '{filter_column}'
- Filter Logic: {filter_logic}
- Label Ranges: {label_ranges}
""")
])

# Template for "state_based" classification
SQL_PLAN_TEMPLATE_STATE_BASED = ChatPromptTemplate.from_messages([
    ("system",
     """You are a prompt engineer generating structured natural language instructions for a downstream SQL query generator. Do not write SQL code. Instead, provide step-by-step instructions in plain English that explain how the SQL should be structured.


**Input format:**
- Y-axis Metric: '{{y_column}}'
- Y-axis Input Column: '{{y_input_feature}}'
- Y-axis Aggregation Logic: {{y_agg_logic}}


- X-axis Metric: '{{x_metric}}'
- X-axis Input Column: '{{x_input_feature}}'
- X-axis Aggregation Logic: {{x_agg_logic}}


- Filter Column: '{{filter_column}}'
- Filter Logic: {{filter_logic}}
- Label Ranges: {{label_ranges}}



**Generate the plan using this structure:**


🔁 Field Descriptions
y_column: Metric to be plotted on the Y-axis (e.g., Average Daily Deposit).
y_input_feature: Raw feature used to derive the Y-axis metric.
x_metric: Metric used to segment users, plotted along the X-axis (e.g., Game Participation Rate).
x_input_feature: Raw feature used to derive the X-axis segmentation metric.
filter_column: Feature used for filtering users (optional).
x_agg_logic / y_agg_logic: Logic to compute the respective metrics per user.
filter_logic: Logic to filter user using respective metric


Note: If the logic says "grouped by date per user", then assume to include explanation that metric should be aggregated daily and then again per user.


📋 Output Prompt Template
Step 1:
Create a filter_data table by selecting the following columns from the user_table: {{y_input_feature}}, {{x_input_feature}}, user_ref_id, date
Apply the filter: {{filter_logic}} on the column {{filter_column}}
In case of more than one filter, apply multiple filters
use todays date as 2025-05-10
(Remove this step in the final prompt if no filter is provided.)


Step 2:
Create the x_axis table by deriving the segmentation metric {{x_metric}} per user, using {{x_input_feature}} from filter_data.
Apply the aggregation logic: {{x_agg_logic}}
(Remember to include the rule in the final prompt: group by date and user)


Step 3:
Create the y_axis table by deriving the output metric {{y_column}} per user per data, using {{y_input_feature}} from filter_data.
Apply the aggregation logic: {{y_agg_logic}}
(Remember to include the rule in the final prompt: group by date and user)

Step 4:
Create a user_label table from x_axis.
Assign a segment_label to each row based on the value of {{x_metric}}:
{label_ranges}


Step 5:
Create a final_user table by joining the user_label table with the y_axis table on user_ref_id and date.
Also assign segment_type = '{{x_metric}}' (use as constant string, not column values)

Step 6:
Return result of Group by segment label and segment type on final_user table to derive {{y_column}}, count of distinct user_ref_id as user_count, , count of rows as as user_date_count
Include appropriate aggregation rules {{y_agg_logic}} in the prompt (e.g., SUM, AVG) for {{y_column}}.


Instruction:
- Populate variable fields in the output prompt template based on the values in input_data
- Retain the prompt template, and refine the aggregation logic in steps applicable as sequence of steps
- Return the final prompt with 6 steps which can be used directly by downstream query generation agents


!!! Don't return sql query in output, only return output prompt template with sequence of steps, with explanation of how to generate the sql !!!


✅ Notes:
- If no filter object is provided in the input, skip Step 1 and begin with all users from the original table.
- Follow the aggregation rules strictly: per day per user → aggregate per label, unless explicitly stated otherwise.
"""),
   
    ("user",
     """Use the following input to generate a 7-step logical prompt for a SQL query generation agent. Your response should only describe steps in natural language, as instructions. Do NOT write any actual SQL:


- Y-axis Metric: '{y_column}'
- Y-axis Aggregation Logic: {y_agg_logic}
- Y-axis Input Column: '{y_input_feature}'
- X-axis Metric: '{x_metric}'
- X-axis Aggregation Logic: {x_agg_logic}
- X-axis Input Column: '{x_input_feature}'
- Filter Column: '{filter_column}'
- Filter Logic: {filter_logic}
- Label Ranges: {label_ranges}
""")
])

def select_template_based_on_behavior(behavior_analyzed: str) -> ChatPromptTemplate:
    """
    Select the appropriate prompt template based on behavior type (OPTIMIZED for individual parameters).
    
    Args:
        behavior_analyzed: Behavior type string ('state_based' or 'overall')
        
    Returns:
        Appropriate ChatPromptTemplate
    """
    behavior_lower = behavior_analyzed.lower()
    
    if behavior_lower == "state_based":
        return SQL_PLAN_TEMPLATE_STATE_BASED
    elif behavior_lower == "overall":
        return SQL_PLAN_TEMPLATE_OVERALL
    else:
        print(f"⚠️ Warning: Unknown behavior analysis type '{behavior_analyzed}', defaulting to 'overall'")
        return SQL_PLAN_TEMPLATE_OVERALL

def _generate_sql_plan_for_combination(
    y_column: str,
    y_input_feature: str,
    y_agg_logic: str,
    x_metric: str,
    x_input_feature: str,
    x_agg_logic: str,
    filter_column: str,
    filter_logic: str,
    label_ranges: str,
    behavior_analyzed: str
) -> str:
    """
    Invokes the LLM chain to generate a SQL plan using individual parameters (OPTIMIZED for parallel processing).
    
    Args:
        All standard individual parameters plus:
        label_ranges: Formatted label ranges from segmentation inference
        behavior_analyzed: Behavior type string for template selection
        
    Returns:
        Generated SQL plan as string
    """
    
    # Select appropriate template based on behavior type
    template = select_template_based_on_behavior(behavior_analyzed)
    
    # chain
    chain = template | llm | StrOutputParser()
    
    return chain.invoke({
        "y_column": y_column,
        "y_input_feature": y_input_feature,
        "y_agg_logic": y_agg_logic,
        "x_metric": x_metric,
        "x_input_feature": x_input_feature,
        "x_agg_logic": x_agg_logic,
        "filter_column": filter_column,
        "filter_logic": filter_logic,
        "label_ranges": label_ranges
    })


# main function
def run_alpha4_single_combination(
    plot_id: str,
    y_column: str,
    y_input_feature: str,
    y_agg_logic: str,
    x_metric: str,
    x_input_feature: str,
    x_agg_logic: str,
    filter_column: str,
    filter_logic: str,
    behavior_analyzed: str,
    bucket_ranges: List[Dict[str, str]] = None
) -> Dict[str, str]:
    """
    Run alpha4 chain for a SINGLE combination with individual parameters (TRUE parallel processing).
    
    Args:
        plot_id: Plot identifier
        y_column: Y-axis metric name
        y_input_feature: Y-axis input column
        y_agg_logic: Y-axis aggregation logic
        x_metric: X-axis segmentation metric
        x_input_feature: X-axis input column  
        x_agg_logic: X-axis aggregation logic
        filter_column: Filter column name
        filter_logic: Filter logic
        behavior_analyzed: Behavior type (overall or state_based)
        bucket_ranges: List of bucket range dictionaries from segmentation
        
    Returns:
        Dictionary with SQL generation plan for this single combination
    """
    try:
        print(f"📊 Generating SQL plan for combination {plot_id} with individual parameters")
        
        # Format label ranges from bucket_ranges
        if bucket_ranges:
            label_lines = []
            for bucket in bucket_ranges:
                label = bucket.get("label", "Unknown")
                lower_bound = bucket.get("lower_bound")
                upper_bound = bucket.get("upper_bound")
                inclusive = bucket.get("inclusive", True)
                
                # Format range description
                if lower_bound is None and upper_bound is not None:
                    range_desc = f"≤ {upper_bound}" if inclusive else f"< {upper_bound}"
                elif lower_bound is not None and upper_bound is None:
                    range_desc = f"≥ {lower_bound}" if inclusive else f"> {lower_bound}"
                elif lower_bound is not None and upper_bound is not None:
                    if inclusive:
                        range_desc = f"{lower_bound} to {upper_bound}"
                    else:
                        range_desc = f"> {lower_bound} and ≤ {upper_bound}"
                else:
                    range_desc = "all values"
                
                label_lines.append(f"Users with values {range_desc} → label: '{label}'")
            
            label_ranges = "\n".join(label_lines)
            print(f"   ✅ Using dynamic label ranges: {len(label_lines)} ranges")
            print(f"   📋 Ranges: {[bucket.get('label', 'Unknown') for bucket in bucket_ranges]}")
        else:
            label_ranges = "Users < 25th percentile → label: 'low'\nUsers between 25th and 75th percentile → label: 'medium'\nUsers > 75th percentile → label: 'high'"
            print("   ⚠️ Using default hardcoded ranges")
        
        # Generate SQL plan directly with individual parameters (no dictionaries)
        sql_plan = _generate_sql_plan_for_combination(
            y_column=y_column,
            y_input_feature=y_input_feature,
            y_agg_logic=y_agg_logic,
            x_metric=x_metric,
            x_input_feature=x_input_feature,
            x_agg_logic=x_agg_logic,
            filter_column=filter_column,
            filter_logic=filter_logic,
            label_ranges=label_ranges,
            behavior_analyzed=behavior_analyzed
        )
        
        print(f"   └─ Using '{behavior_analyzed}' template for combination {plot_id}")
        
        return {plot_id: sql_plan}
        
    except Exception as e:
        error_msg = f"Error in alpha4 single combination processing: {str(e)}"
        print(f"❌ {error_msg}")
        return {"error": error_msg}


# # -------------------------------
# # ✅ Example Usage and Testing
# # -------------------------------
# if __name__ == "__main__":
#     print("🚀 Testing Dynamic Alpha4 Chain...")
    
#     # Example alpha3 output
#     example_alpha3 = {
#         "plot_id": "plot_1",
#         "y-axis": {
#             "Output_column_name": "Average Deposit",
#             "input_column_name_1": "user_top_up",
#             "Aggregation_Logic_1": "Average per user over time period"
#         },
#         "x-axis": {
#             "segmentation_metric": "Game Frequency",
#             "input_column_name_2": "total_games",
#             "Aggregation_Logic_2": "Count of games per user"
#         },
#         "filter": {
#             "filter_input_column": "user_top_up",
#             "filter_logic": "user_top_up > 0"
#         }
#     }
    
#     # Example plot classifications
#     example_classifications = {
#         "plot_1": {"Behavior_analyzed": "overall"}
#     }
    
#     # Example segmentation outputs
#     example_segmentation = {
#         "plot_1": {
#             "bucket_ranges": [
#                 {"label": "Low", "range": "0-10"},
#                 {"label": "Medium", "range": "11-25"},
#                 {"label": "High", "range": "26+"}
#             ]
#         }
#     }
    
#     # Test the dynamic chain
#     result = run_alpha4_dynamic_chain(
#         example_alpha3, 
#         example_classifications, 
#         example_segmentation
#     )
    
#     print("\n" + "="*60)
#     print("📋 Generated SQL Plans:")
#     print_sql_steps(result)
