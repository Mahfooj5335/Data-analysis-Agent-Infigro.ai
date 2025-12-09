import os
from typing import Dict, List, Any
from dotenv import load_dotenv
from langchain.prompts import ChatPromptTemplate
from langchain_openai import ChatOpenAI
from langchain_core.output_parsers import StrOutputParser
import itertools

load_dotenv()
openai_api_key = os.getenv("OPENAI_API_KEY")

# Initialize the LLM
llm = ChatOpenAI(model="gpt-4o-mini", temperature=0, openai_api_key=openai_api_key)


TRENDLINE_SQL_PLAN_TEMPLATE = ChatPromptTemplate.from_messages([
    ("system",
     """You are a prompt engineer generating structured natural language instructions for a downstream SQL query generator. Do not write SQL code. Instead, provide step-by-step instructions in plain English that explain how the SQL should be structured.


Instruction:
- Populate variable fields in the output prompt template based on the values in input_data
Retain the prompt template, and refine the aggregation logic in steps applicable  as sequence of steps
Return the final prompt with 8 steps which can be used directly by downstream query generation agents
**Dependency Rule:** If the 'Y-axis Aggregation Logic' depends on a column created in the X-axis step, Step 3 must use the 'x_axis' table as its source. Otherwise, Step 3 uses the table from Step 1.
!!! Don't return sql query in output, only return output prompt template with sequence of steps, with explanation of how to generate the sql !!!


**Input format:**
- Y-axis Input Column: '{{y_input_feature}}'
- Y-axis Aggregation Logic: {{y_agg_logic}}
- Y-axis Metric: {{y_column}} (derive it based on {{y_input_feature}} and {{y_agg_logic}})




- X-axis Input Column: {{x_input_feature}}
- X-axis Aggregation Logic: {{x_agg_logic}}
- X-axis Metric: {{x_metric}} (derive it based on {{x_input_feature}} and {{x_agg_logic}})


- Segmentation Input Column: {{segmentation_column}}
- Segmentation Logic: {{segmentation_logic}}
 - Segmentation metric: {{segmentation_metric}} (derive it based on {{segmentation_column}} and {{segmentation_logic}})
 - filter_1_input_column: {{filter_1_input_column}}
 - filter_1_Metric : {{filter_1_Metric}}
 - filter_1_Logic: {{filter_1_Logic}}
 - filter_2_input_column: {{filter_2_input_column}}
 - filter_2_Metric : {{filter_2_Metric}}
 - filter_2_Logic: {{filter_2_Logic}}
- Label Ranges: {{label_ranges}}


**Generate the plan using this structure:**
🔁 Field Descriptions
y_column: Metric to be plotted on the Y-axis (e.g., Total Deposits).
y_input_feature: Raw feature used to derive the Y-axis metric.
y_agg_logic:  Logic to compute the respective metric.
x_metric: Timeline or sequence of events metric defined with time granularity and reference point plotted along the X-axis (e.g., `days_since_bonus_granted`).
x_input_feature: Raw feature used to derive the X-axis metric.
x_agg_logic: Logic to compute the respective metric.
Segmentation_metric: Metric to segment users (e.g., Total Deposits)
segmentation_input_feature: Raw feature used to derive the segmentation_metric
segmentation_logic: Logic to segment users using respective metric
filter_column: Feature used for filtering users (optional).
filter_logic: Logic to filter user using respective metric




Instructions:


Step 1:
 Create a filter_data table by selecting the following columns from the user_table: {{y_input_feature}}, {{x_input_feature}}, user_ref_id,  date , {{segmentation_column}}
Apply the filter:
{{filter_1_Logic}} on the column {{filter_1_input_column}}  and {{filter_2_Logic}}
 on the column {{filter_2_input_column}}
 (Remove the step  in the final prompt if no filter is provided.)
Step 2:
 Create the x_axis table with columns {{y_input_feature}} and {{segmentation_column}} and derive the x-axis metric {{x_metric}} per user, using {{x_input_feature}} from filter_data.
 Apply the aggregation logic:
 {{x_agg_logic}}
 (Remove the step  in the final prompt if there is no aggregation logic mentioned over the {{x_input_feature}} column)




Step 3:
 Create the y_aggregated table by deriving the output metric {{y_column}}  per user and {{x_metric}}, using {{y_input_feature}}  from x_axis.


Apply the aggregation logic:
 {{y_agg_logic}} to derive {{y_column}}
 (Remember to include the rule in final prompt: group by user and {{x_metric}} )
 


Step 4:
 Create the segment_aggregated table by deriving the metric {{segmentation_metric}} per user using {{segmentation_column}}  from x_axis.
 Apply the aggregation logic:
{{segmentation_logic}} to derive {{segmentation_metric}}
 (Remember to include the rule in final prompt: group by user)
Step 5:
Create a user_label table from segment_aggregated.
Assign a segment_label to each row based on the value of {{segmentation_metric}}:
{label_ranges}


Step 6:
 Create a final_user table by joining the user_label table with the y_aggregated table on user_ref_id 
Also assign the name of  '{{segmentation_metric}}' as segment_type (use as constant string, not column values)

 
Step 7:
return result of Group by segment label, segment type and {{x_metric}} on final_user table to derive aggregated {{y_column}}
include appropriate aggregation rules in the prompt (e.g., SUM, AVG) for {{y_column}}.


Instruction:
- Populate variable fields in the output prompt template based on the values in input_data
- Retain the prompt template, and refine the aggregation logic in steps applicable as sequence of steps
- Return the final prompt with 7 steps which can be used directly by downstream query generation agents


!!! Don't return sql query in output, only return output prompt template with sequence of steps, with explanation of how to generate the sql !!!


✅ Notes:
- If no filter object is provided in the input, skip Step 1 and begin with all users from the original table.
- Follow the aggregation rules strictly: per day per user → aggregate per label, unless explicitly stated otherwise.


"""),
    ("user",
     """Use the following input to generate a 7-step logical prompt for a SQL query generation agent. Your response should only describe steps in natural language, as instructions. Do NOT write any actual SQL
- Y-axis Metric: '{y_column}'
- Y-axis Aggregation Logic: {y_agg_logic}
- Y-axis Input Column: '{y_input_feature}'
- X-axis (Time Column): '{x_column}'
- Segmentation Metric: '{segment_column}'
- X-axis Metric: '{x_metric}' (uses input column '{x_input_feature}')
- X-axis Aggregation Logic: {x_agg_logic}
- Segmentation Logic: {segmentation_logic}
- Segmentation Input Column: '{segment_input_feature}'
 - filter_1_input_column: {filter_1_input_column}
 - filter_1_Metric : {filter_1_Metric}
 - filter_1_Logic: {filter_1_Logic}
 - filter_2_input_column: {filter_2_input_column}
 - filter_2_Metric : {filter_2_Metric}
 - filter_2_Logic: {filter_2_Logic}
- Label Ranges: {label_ranges}

""")
])


trendline_chain = TRENDLINE_SQL_PLAN_TEMPLATE | llm | StrOutputParser()


def _generate_trendline_sql_plan_for_combination(
    y_column: str,
    y_input_feature: str,
    y_agg_logic: str,
    x_column: str,
    x_metric: str,
    x_input_feature: str,
    x_agg_logic: str,
    segment_column: str,
    segment_input_feature: str,
    segmentation_logic: str,
    label_ranges: str = "Users < 25th percentile → label: 'low'\nUsers between 25th and 75th percentile → label: 'medium'\nUsers > 75th percentile → label: 'high'",
    filter_1_input_column: str = "",
    filter_1_Metric: str = "",
    filter_1_Logic: str = "",
    filter_2_input_column: str = "",
    filter_2_Metric: str = "",
    filter_2_Logic: str = ""
) -> str:
    """Invokes the LLM chain to generate a 8-step SQL plan for a trendline plot."""
    return trendline_chain.invoke({
        "y_column": y_column,
        "y_input_feature": y_input_feature,
        "y_agg_logic": y_agg_logic,
        "x_column": x_column,
        "x_metric": x_metric,
        "x_input_feature": x_input_feature,
        "x_agg_logic": x_agg_logic,
        "segment_column": segment_column,
        "segment_input_feature": segment_input_feature,
        "segmentation_logic": segmentation_logic,
        "label_ranges": label_ranges,
        "filter_1_input_column": filter_1_input_column,
        "filter_1_Metric": filter_1_Metric,
        "filter_1_Logic": filter_1_Logic,
        "filter_2_input_column": filter_2_input_column,
        "filter_2_Metric": filter_2_Metric,
        "filter_2_Logic": filter_2_Logic
    })


#  Processing Trend3 Output ...

def process_single_trend_combination(plot_data: Dict, plot_number: str, combination_index: int, label_ranges: str = None) -> Dict:
    """Process a single combination from trend3 output with optional dynamic label ranges"""
    try:
        # Format label ranges for the prompt
        if label_ranges and isinstance(label_ranges, list) and len(label_ranges) > 0:
            # Convert bucket ranges to label assignment format
            label_assignments = []
            for bucket in label_ranges:
                label = bucket.get("label", "Unknown")
                lower_bound = bucket.get("lower_bound")
                upper_bound = bucket.get("upper_bound")
                
                if lower_bound is not None and upper_bound is not None:
                    if upper_bound == 0:  # Special case for inactive users
                        label_assignments.append(f"Users = 0 → label: '{label}'")
                    else:
                        label_assignments.append(f"Users between {lower_bound} and {upper_bound} → label: '{label}'")
                elif lower_bound is not None and upper_bound is None:
                    label_assignments.append(f"Users > {lower_bound} → label: '{label}'")
                elif lower_bound is None and upper_bound is not None:
                    label_assignments.append(f"Users ≤ {upper_bound} → label: '{label}'")
            
            formatted_label_ranges = "\n".join(label_assignments)
            print(f"🎯 Using dynamic label ranges: {len(label_ranges)} ranges")
        else:
            # Use default label ranges
            formatted_label_ranges = "Users < 25th percentile → label: 'low'\nUsers between 25th and 75th percentile → label: 'medium'\nUsers > 75th percentile → label: 'high'"
            print(f"⚠️ Using default label ranges")
        
        # Extract filter information from plot_data (support both filter1 and filter2)
        feature_name = plot_data.get("filter_1_input_column", "")
        feature_logic = plot_data.get("filter_1_Logic", "")
        filter_metric = plot_data.get("filter_1_Metric", "")
        feature_name_2 = plot_data.get("filter_2_input_column", "")
        feature_logic_2 = plot_data.get("filter_2_Logic", "")
        filter_metric_2 = plot_data.get("filter_2_Metric", "")

        # Generate SQL plan for this combination
        plan = _generate_trendline_sql_plan_for_combination(
            y_column=plot_data["Y-axis Metric"],
            y_input_feature=plot_data["Y-axis Input Column"],
            y_agg_logic=plot_data["Y-axis Aggregation Logic"],
            x_column=plot_data["X-axis Input Column"],
            x_metric=plot_data["X-axis Metric"],
            x_input_feature=plot_data["X-axis Input Column"],
            x_agg_logic=plot_data["X-axis Aggregation Logic"],
            segment_column=plot_data["Segmentation Metric"],
            segment_input_feature=plot_data["Segmentation Input Column"],
            segmentation_logic=plot_data["Segmentation Logic"],
            label_ranges=formatted_label_ranges,
            filter_1_input_column=feature_name,
            filter_1_Metric=filter_metric,
            filter_1_Logic=feature_logic,
            filter_2_input_column=feature_name_2,
            filter_2_Metric=filter_metric_2,
            filter_2_Logic=feature_logic_2
        )
        
        combination_key = f"{plot_data['Y-axis Metric']} by {plot_data['Segmentation Metric']} over {plot_data['X-axis Input Column']}"
        
        return {
            "combination_index": combination_index,
            "plot_number": plot_number,
            "combination_key": combination_key,
            "sql_plan": plan,
            "plot_data": plot_data,
            "label_ranges_used": formatted_label_ranges,
            "has_error": False
        }
        
    except Exception as e:
        return {
            "combination_index": combination_index,
            "plot_number": plot_number,
            "combination_key": "error",
            "sql_plan": None,
            "plot_data": plot_data,
            "label_ranges_used": None,
            "has_error": True,
            "error": str(e)
        }
